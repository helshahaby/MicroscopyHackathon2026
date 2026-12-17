"""Train + cross-validate the learned vision layer on TRAINING-sample chunks (GroupKFold by synthesis).

Outputs: models/chunk_model.pkl (fit on all training samples), outputs/vision_cv_report.json, outputs/vision_cv_tubes.csv
"""
import glob, json, pickle
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from cnt_autopilot.vision.measure import FEATURES, ChunkModel, MeasureConfig, _suppress, _link
from cnt_autopilot.evaluation.matching import match

df = pd.read_csv("outputs/chunks_train.csv")
X, y, g = df[FEATURES].to_numpy(float), df.label.to_numpy(), df.sid.to_numpy()
pos = (df.label == 1).to_numpy()
tgt = np.log(df.true_d / df.d_nm).to_numpy()

def fit_models(tr):
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0).fit(X[tr], y[tr])
    trp = tr[pos[tr]]
    reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0, random_state=0).fit(X[trp], tgt[trp])
    # residual sd model from out-of-bag-ish residuals (in-sample residuals are optimistic; inflate by 1.25)
    res = np.abs(tgt[trp] - reg.predict(X[trp])) * 1.25 + 0.01
    sd = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=7, random_state=0).fit(X[trp], np.log(res * 1.2533))
    return clf, reg, sd

oof_p, oof_lr = np.zeros(len(df)), np.zeros(len(df))
gkf = GroupKFold(n_splits=5)
folds = {}
for k, (tr, te) in enumerate(gkf.split(X, y, g)):
    clf, reg, sd = fit_models(tr)
    oof_p[te] = clf.predict_proba(X[te])[:, 1]; oof_lr[te] = reg.predict(X[te])
    for s in set(g[te]): folds[s] = ChunkModel(clf, reg, sd, FEATURES, {"fold": k})
df["p_oof"], df["d_cal_oof"] = oof_p, df.d_nm * np.exp(oof_lr)
auc = roc_auc_score(y, oof_p)
acc = df[df.p_oof >= 0.5]
m = acc.true_d.notna()
rel = (acc.d_cal_oof[m] - acc.true_d[m]) / acc.true_d[m]
print(f"chunks {len(df)}, positives {y.mean():.3f}; OOF AUC {auc:.3f}; accepted {len(acc)} (precision {acc.label.mean():.3f}, recall {(acc.label.sum()/max(y.sum(),1)):.3f})")
print(f"accepted & matched: median rel err {np.median(rel):+.4f}, MAD-rel {np.median(np.abs(rel-np.median(rel))):.4f}, |rel|>10%: {(np.abs(rel)>0.1).mean():.3f}")

# End-to-end, tube level, held-out by synthesis: apply that fold's model to the cached chunks, then suppress + link.
rows = []
cfg = MeasureConfig()
for f in sorted(glob.glob("outputs/chunks/*.pkl")):
    d = pickle.load(open(f, "rb")); meta, chunks = d["meta"], d["chunks"]
    if meta["sid"] not in folds: continue
    model = folds[meta["sid"]]; model.apply(chunks)
    tubes = _link(_suppress([c for c in chunks if c.p_good >= cfg.p_accept], meta["dx"] * 1e9), meta["dx"] * 1e9)
    for t in tubes:
        tr = match(t.p0, t.p1, meta["tubes"], meta["dx"] * 1e9, tol_nm=1.0)
        rows.append({"file": f.split("\\")[-1].split("/")[-1], "sid": meta["sid"], "imaging": meta["imaging"], "d": t.d_nm, "sd": t.sd_nm, "conf": t.confidence,
                     "flags": ",".join(t.flags), "len": t.length_nm, "true_d": tr["outer_nm"] if tr else np.nan,
                     "true_bundle": bool(tr and tr["bundle"] != 0), "strand": str(tr["strand"]) if tr else ""})
tb = pd.DataFrame(rows); tb.to_csv("outputs/vision_cv_tubes.csv", index=False)
tb["rel"] = (tb.d - tb.true_d) / tb.true_d
rep = {"chunk_auc": auc, "n_chunks": len(df)}
for im, sub in tb.groupby("imaging"):
    mm = sub.true_d.notna()
    r = sub.rel[mm]
    rep[im] = {"tubes": len(sub), "false_pos_rate": float(1 - mm.mean()), "median_rel_err": float(np.median(r)), "mad_rel": float(np.median(np.abs(r - np.median(r)))),
               "frac_within_10pct": float((np.abs(r) < 0.1).mean()), "abs_err_nm_median": float(np.median(np.abs(sub.d[mm] - sub.true_d[mm]))),
               "bundle_frac": float(sub.true_bundle[mm].mean())}
    print(im, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in rep[im].items()}))
json.dump(rep, open("outputs/vision_cv_report.json", "w"), indent=1)
clf, reg, sd = fit_models(np.arange(len(df)))
ChunkModel(clf, reg, sd, FEATURES, {"trained_on": sorted(set(g)), "cv": rep}).save()
with open("models/chunk_model_cv.pkl", "wb") as fh:
    pickle.dump(folds, fh)  # sid -> model that did NOT see that training sample (for leakage-free tuning runs)
print("saved models/chunk_model.pkl")

# ---------------------------------------------------------------- detection recall vs diameter (held-out folds)
def visible_len_px(pa, pb, n=512):
    """Length of segment pa-pb (row, col px) inside the frame, by Liang-Barsky clipping."""
    p, q = np.array(pa, float), np.array(pb, float); d = q - p; t0, t1 = 0.0, 1.0
    for k in range(2):
        for lim, sgn in ((0.0, -1), (n - 1.0, 1)):
            num, den = sgn * (lim - p[k]), sgn * d[k]
            if abs(den) < 1e-12:
                if num < 0: return 0.0
                continue
            t = num / den
            if den > 0: t1 = min(t1, t)
            else: t0 = max(t0, t)
    return max(t1 - t0, 0.0) * float(np.hypot(*d))

from sklearn.linear_model import LogisticRegression
det_rows = []
for f in sorted(glob.glob("outputs/chunks/*.pkl")):
    d = pickle.load(open(f, "rb")); meta = d["meta"]; dx_nm = meta["dx"] * 1e9
    vis = {}
    for t in meta["tubes"]:
        vis.setdefault(t["strand"], [t["outer_nm"], 0.0])[1] += visible_len_px(t["pa"], t["pb"]) * dx_nm
    found = set(tb[tb.file == f.replace("\\", "/").split("/")[-1]].strand)
    for s, (dd, L) in vis.items():
        if L >= 15.0:
            det_rows.append({"imaging": meta["imaging"], "d": dd, "len": L, "found": str(s) in found})
det = pd.DataFrame(det_rows); det.to_csv("outputs/detection_recall.csv", index=False)
curves = {}
for im, sub in det.groupby("imaging"):
    lr = LogisticRegression(C=10.0).fit(np.c_[np.log(sub.d)], sub.found.astype(int))
    curves[im] = {"a": float(lr.intercept_[0]), "b": float(lr.coef_[0, 0]), "n": int(len(sub))}
    bins = pd.cut(sub.d, [0, 1, 1.5, 2.5, 4, 7, 11, 30])
    print(im, "recall by true d:", sub.groupby(bins, observed=True).found.agg(["mean", "count"]).round(2).to_dict("index"))
json.dump(curves, open("models/detection.json", "w"), indent=1)
print("detection curves:", curves)
