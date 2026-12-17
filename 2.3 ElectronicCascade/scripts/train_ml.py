"""Train and compare the ML models on synthetic training data (seed 2001); evaluate on synthetic val (seed 1001),
synthetic holdout (seed 3001) and the official dev split with the official scorer.

Models (theta, eps regression; w0/w1 3-class classification; plus an 86-class model probability for the ensemble):
  rf_phys      Random Forest on physics features
  et_phys      Extra Trees on physics features
  lgbm_phys    LightGBM on physics features                        ("physics-aware feature regression")
  multi_ridge  multi-output Ridge on physics + PCA(image)          (MultiOutputRegressor)
  mlp_img      MLP spectral encoder on PCA(edge-calibrated image)  (neural network)
  lgbm_all     LightGBM on physics features + PCA(image)
  *_nominal    same image models with the nominal gate calibration (ablation: what the calibration buys)

    python scripts/train_ml.py
"""
import json, sys, time
from pathlib import Path
import numpy as np
import joblib
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, ExtraTreesRegressor, ExtraTreesClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.model_selection import KFold, cross_val_predict
import lightgbm as lgb
from cascade_ai.data import theory_table, theory_names
from cascade_ai.evaluate import score_preds

ROOT = Path(__file__).resolve().parents[1]
F = ROOT / "outputs" / "features"
LAB = {r["name"]: r for r in theory_table()}
NAMES = theory_names()
W_CLASSES = np.array([0.7, 0.8, 0.9])


def load(name):
    d = np.load(F / f"{name}.npz", allow_pickle=False)
    out = {k: d[k] for k in d.files}
    out["img"] = out["img"].astype(np.float32); out["img_nom"] = out["img_nom"].astype(np.float32)
    if out["cascade"][0]:
        out["y"] = np.array([[LAB[c]["theta"], LAB[c]["eps"], LAB[c]["w0w1"]] for c in out["cascade"]])
        out["cls"] = np.array([NAMES.index(c) for c in out["cascade"]])
    return out


def snap(theta, eps, w):
    return np.clip(np.round(theta / 0.02) * 0.02, 1.0, 1.1), np.clip(np.round(eps), 4, 10), w


def official(ds, th, ep, w):
    preds = {i: dict(theta=float(a), eps=float(b), w0w1=float(c)) for i, a, b, c in zip(ds["ids"], th, ep, w)}
    ans = {i: dict(level=l, theta=y[0], eps=y[1], w0w1=y[2]) for i, l, y in zip(ds["ids"], ds["level"], ds["y"])}
    return score_preds(preds, ans)


def lgb_reg():
    return lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1,
                             colsample_bytree=0.5, min_child_samples=10, verbose=-1, n_jobs=4)


def lgb_clf():
    return lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.5, min_child_samples=10, verbose=-1, n_jobs=4)


def main():
    t0 = time.time()
    tr, sets = load("train"), {k: load(k) for k in ("val", "holdout", "dev", "test")}
    pca = PCA(96, random_state=0).fit(tr["img"])
    pca_nom = PCA(96, random_state=0).fit(tr["img_nom"])
    def rep(ds, kind):
        if kind == "phys": return ds["phys"]
        if kind == "img": return pca.transform(ds["img"])
        if kind == "img_nom": return pca_nom.transform(ds["img_nom"])
        if kind == "all": return np.hstack([ds["phys"], pca.transform(ds["img"])])
    specs = {
        "rf_phys":      ("phys", lambda: RandomForestRegressor(400, min_samples_leaf=2, max_features=0.3, n_jobs=4, random_state=0),
                         lambda: RandomForestClassifier(400, max_features=0.3, n_jobs=4, random_state=0)),
        "et_phys":      ("phys", lambda: ExtraTreesRegressor(600, min_samples_leaf=1, max_features=0.5, n_jobs=4, random_state=0),
                         lambda: ExtraTreesClassifier(600, max_features=0.5, n_jobs=4, random_state=0)),
        "lgbm_phys":    ("phys", None, lgb_clf),
        "multi_ridge":  ("all", lambda: make_pipeline(StandardScaler(), MultiOutputRegressor(Ridge(3.0))),
                         lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000))),
        "mlp_img":      ("img", lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(256, 128), alpha=1e-3, max_iter=600, early_stopping=True, random_state=0)),
                         lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3, max_iter=600, early_stopping=True, random_state=0))),
        "mlp_img_nominal": ("img_nom", lambda: make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(256, 128), alpha=1e-3, max_iter=600, early_stopping=True, random_state=0)),
                            lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3, max_iter=600, early_stopping=True, random_state=0))),
        "lgbm_all":     ("all", None, lgb_clf),
    }
    results, probs = {}, {}
    kf = KFold(5, shuffle=True, random_state=0)
    for name, (kind, reg_f, clf_f) in specs.items():
        t = time.time()
        Xtr = rep(tr, kind)
        y = tr["y"]; ys = (y[:, :2] - y[:, :2].mean(0)) / y[:, :2].std(0)
        if reg_f is None:        # LightGBM: one regressor per target
            regs = [lgb_reg().fit(Xtr, y[:, k]) for k in (0, 1)]
            predict_te = lambda X: np.stack([r.predict(X) for r in regs], 1)
            cv = np.stack([cross_val_predict(lgb_reg(), Xtr, y[:, k], cv=kf) for k in (0, 1)], 1)
        else:
            reg = reg_f().fit(Xtr, ys)
            m, s = y[:, :2].mean(0), y[:, :2].std(0)
            predict_te = lambda X, reg=reg, m=m, s=s: reg.predict(X) * s + m
            cv = cross_val_predict(reg_f(), Xtr, ys, cv=kf) * s + m
        wclf = (clf_f()).fit(Xtr, (np.round(y[:, 2] * 10) - 7).astype(int))
        cclf = (clf_f()).fit(Xtr, tr["cls"]) if name in ("et_phys", "lgbm_all", "mlp_img", "rf_phys") else None
        res = dict(cv_mae_theta=float(np.mean(np.abs(cv[:, 0] - y[:, 0]))), cv_mae_eps=float(np.mean(np.abs(cv[:, 1] - y[:, 1]))))
        for sn, ds in sets.items():
            X = rep(ds, kind)
            pr = predict_te(X)
            pw = W_CLASSES[wclf.predict(X)]
            if cclf is not None:
                P = np.zeros((len(X), len(NAMES))); P[:, cclf.classes_] = cclf.predict_proba(X)
                probs[(name, sn)] = P
            if "y" not in ds:
                continue
            th, ep, w = snap(pr[:, 0], pr[:, 1], pw)
            sc = official(ds, th, ep, w)
            res[sn] = dict(overall=sc["overall"], **{f"near_{l}": sc[l]["near"] for l in ("easy", "medium", "hard")},
                           mae_theta=float(np.mean(np.abs(pr[:, 0] - ds["y"][:, 0]))),
                           mae_eps=float(np.mean(np.abs(pr[:, 1] - ds["y"][:, 1]))),
                           acc_w=float(np.mean(np.abs(pw - ds["y"][:, 2]) < 1e-6)),
                           w_confusion=_conf(ds["y"][:, 2], pw))
        results[name] = res
        print(f"{name:16s} {time.time() - t:5.0f}s  cv|dth|={res['cv_mae_theta']:.4f} cv|deps|={res['cv_mae_eps']:.3f}  " +
              "  ".join(f"{sn}:{res[sn]['overall']:.3f}(w {res[sn]['acc_w']:.2f})" for sn in ("val", "holdout", "dev")), flush=True)
    (ROOT / "outputs" / "ml_results.json").write_text(json.dumps(results, indent=1))
    np.savez_compressed(ROOT / "outputs" / "scores" / "ml_class_probs.npz",
                        **{f"{m}__{s}": P for (m, s), P in probs.items()},
                        **{f"ids__{s}": sets[s]["ids"] for s in sets})
    joblib.dump(dict(pca=pca), ROOT / "models" / "pca_image.joblib")
    print(f"done in {time.time() - t0:.0f}s")


def _conf(yt, yp):
    M = np.zeros((3, 3), int)
    for a, b in zip(yt, yp):
        M[int(round(a * 10)) - 7, int(round(b * 10)) - 7] += 1
    return M.tolist()


if __name__ == "__main__":
    main()
