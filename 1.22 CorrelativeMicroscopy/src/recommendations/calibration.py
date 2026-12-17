"""Measurable information-gain framework: leakage-controlled retrospective validation and calibration.

Scientific targets
------------------
T  "surface geometry": the height difference Δh of a feature relative to its surround (µm), revealed by AFM.
C  "composition"     : the Cu Lα line-fraction difference of a feature (brass only), revealed by EDS.

Predicted information gain (defined before the hidden modality is revealed)
---------------------------------------------------------------------------
For a Gaussian predictive distribution Δ ~ N(μ_pred, σ_pred²) and a measurement with noise σ_meas, the expected
information gained about Δ by measuring it is the mutual information
        G_pred = ½·log2(1 + σ_pred² / σ_meas²)            [bits]
σ_pred comes from a heteroscedastic predictive model fitted on *training* features only (nested inner CV residuals);
σ_meas is the median measurement uncertainty of the *training* features (an instrument prior).

Realised information (after reveal)
-----------------------------------
e = Δ_measured − μ_pred;  per feature  G_real = ½·log2(1 + e² / σ_meas²).
For a calibrated model E[e²] = σ_pred², so per bin the empirical gain ½·log2(1 + mean(e²)/σ_meas²) should equal the
mean predicted gain.  Calibration is assessed by (i) binned predicted-vs-empirical gain with bootstrap CIs and mean
absolute calibration error (MACE, bits), (ii) predictive-interval coverage of z = e / √(σ_pred² + σ_i²) at 68/95 %.
Ranking is assessed by Spearman/Pearson of G_pred vs G_real with bootstrap CIs and top-quintile capture.

Leakage controls
----------------
* Features were detected from non-hidden modalities (BSD/SE/EDS for AFM experiments); features derived from the
  hidden modality are excluded (e.g. EDS phase features when EDS is hidden).
* Predictors never include the hidden modality.  The BSD-height-estimate channel is calibrated against AFM; because
  the regression re-scales it on training folds its magnitude cancels, but the κx/κy ratio was set from all AFM data —
  a *strict* variant excluding it is always reported as well.
* Spatial cross-validation: contiguous strips in x; training features within ``BUFFER_UM`` of a test strip are dropped.
* σ_meas, model coefficients and the variance model are fitted on training folds only.

Statistical support gate: calibration is only called "evaluable" with ≥ 30 held-out predictions from ≥ 3 independent
spatial folds; otherwise the result is reported as *not statistically supported*.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
from scipy import stats
from scipy.optimize import nnls

BUFFER_UM = 1.0
MIN_TEST_N = 30
MIN_FOLDS = 3
RIDGE_ALPHA = 1.0
SEED = 0


# ------------------------------------------------------------------------------------------------ data assembly
def _diff(f: dict, key: str):
    c = f.get("contrasts", {}).get(key, {})
    return c.get("difference") if c.get("status") == "measured" else None


def assemble(features: list[dict], target: str, predictors: list[str], material: str) -> dict:
    """Rows = features with the target revealed and all predictors measured.  Returns arrays + bookkeeping."""
    rows, excluded = [], {"target_unavailable": 0, "predictor_missing": 0, "derived_from_hidden_modality": 0,
                          "below_resolution": 0}
    for f in features:
        if target == "T":
            a = f.get("afm", {})
            if a.get("status") != "measured":
                excluded["target_unavailable"] += 1
                continue
            y, s = a["height_difference_um"], a["height_difference_total_uncertainty_um"]
        else:  # C: EDS line fraction (brass)
            if f["feature_id"].startswith(("BR-PH", "BR-PB")):        # EDS-derived features → leakage
                excluded["derived_from_hidden_modality"] += 1
                continue
            c = f.get("contrasts", {}).get("eds_Cu_fraction_L", {})
            if c.get("status") != "measured":
                excluded["target_unavailable"] += 1
                continue
            if f.get("eds_resolution_status") != "resolved":
                excluded["below_resolution"] += 1
                continue
            y, s = c["difference"], c["difference_se"]
        x = []
        for p in predictors:
            if p == "log_area":
                x.append(np.log(f["area_um2"]))
            else:
                v = _diff(f, p)
                x.append(v)
        if any(v is None or not np.isfinite(v) for v in x) or not np.isfinite(y):
            excluded["predictor_missing"] += 1
            continue
        rows.append((f["feature_id"], f["field"], f["centroid_x_um"], f["centroid_y_um"], y, s, x))
    if not rows:
        return {"n": 0, "excluded": excluded}
    ids, fields, xs, ys, Y, S, X = zip(*rows)
    return {"n": len(rows), "ids": list(ids), "fields": list(fields), "x_um": np.array(xs), "y_um": np.array(ys),
            "Y": np.array(Y, float), "S": np.array(S, float), "X": np.array(X, float), "excluded": excluded,
            "predictors": predictors}


# ------------------------------------------------------------------------------------------------ model
def _ridge_fit(X, y, alpha=RIDGE_ALPHA):
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = (X - mu) / sd
    A = np.c_[Z, np.ones(len(Z))]
    reg = alpha * np.eye(A.shape[1])
    reg[-1, -1] = 0
    w = np.linalg.solve(A.T @ A + reg, A.T @ y)
    return (mu, sd, w)


def _ridge_pred(model, X):
    mu, sd, w = model
    return np.c_[(X - mu) / sd, np.ones(len(X))] @ w


def _strip_folds(x, k):
    order = np.argsort(x)
    folds = np.empty(len(x), int)
    for i, chunk in enumerate(np.array_split(order, k)):
        folds[chunk] = i
    return folds


def _fit_with_variance(Xtr, ytr, xtr_um, inner_k=4):
    """Mean model on all training data; variance model res² ≈ c0 + c1·μ² fitted (NNLS) on nested inner-CV residuals."""
    model = _ridge_fit(Xtr, ytr)
    k = min(inner_k, max(2, len(ytr) // 5))
    f_in = _strip_folds(xtr_um, k)
    res = np.full(len(ytr), np.nan)
    mu_in = np.full(len(ytr), np.nan)
    for j in range(k):
        te = f_in == j
        if te.sum() == 0 or (~te).sum() < Xtr.shape[1] + 2:
            continue
        mdl = _ridge_fit(Xtr[~te], ytr[~te])
        mu_in[te] = _ridge_pred(mdl, Xtr[te])
        res[te] = ytr[te] - mu_in[te]
    ok = np.isfinite(res)
    A = np.c_[np.ones(ok.sum()), mu_in[ok] ** 2]
    c, _ = nnls(A, res[ok] ** 2)
    if c[0] <= 0:
        c[0] = max(np.median(res[ok] ** 2) * 0.1, 1e-12)
    return model, c


def gain(var_pred, var_meas):
    return 0.5 * np.log2(1.0 + var_pred / var_meas)


def _boot_ci(fn, *arrs, n=2000, seed=SEED):
    r = np.random.default_rng(seed)
    N = len(arrs[0])
    vals = []
    for _ in range(n):
        i = r.integers(0, N, N)
        try:
            v = fn(*[a[i] for a in arrs])
        except Exception:
            continue
        if np.isfinite(v):
            vals.append(v)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if len(vals) > 50 else [None, None]


def crossvalidate(D: dict, k: int = 5) -> dict:
    n = D["n"]
    if n < 12:
        return {"status": "not statistically supported", "reason": f"only {n} usable features (need ≥12 to fit, "
                f"≥{MIN_TEST_N} held-out for calibration)", "n": n}
    k = int(min(k, max(2, n // 8)))
    folds = _strip_folds(D["x_um"], k)
    mu = np.full(n, np.nan)
    sp = np.full(n, np.nan)
    sm = np.full(n, np.nan)
    used_folds = 0
    for j in range(k):
        te = folds == j
        x_lo, x_hi = D["x_um"][te].min(), D["x_um"][te].max()
        tr = (~te) & ((D["x_um"] < x_lo - BUFFER_UM) | (D["x_um"] > x_hi + BUFFER_UM))
        if tr.sum() < D["X"].shape[1] + 6:
            continue
        model, c = _fit_with_variance(D["X"][tr], D["Y"][tr], D["x_um"][tr])
        mu[te] = _ridge_pred(model, D["X"][te])
        sp[te] = np.sqrt(c[0] + c[1] * mu[te] ** 2)
        sm[te] = np.median(D["S"][tr])          # instrument prior from training features only
        used_folds += 1
    ok = np.isfinite(mu)
    e = D["Y"] - mu
    Gp = gain(sp ** 2, sm ** 2)
    Gr = gain(e ** 2, sm ** 2)
    z = e / np.sqrt(sp ** 2 + D["S"] ** 2)
    res = {"n_heldout": int(ok.sum()), "n_folds_used": used_folds, "k": k, "buffer_um": BUFFER_UM,
           "predictors": D["predictors"], "excluded": D["excluded"]}
    if ok.sum() < 8:
        res["status"] = "not statistically supported"
        res["reason"] = (f"only {n} usable features after leakage/resolution exclusions; spatial training folds too small "
                         f"(need ≥{D['X'].shape[1] + 6} per training set)")
        return res
    Gp_, Gr_, e_, sp_, z_ = Gp[ok], Gr[ok], e[ok], sp[ok], z[ok]
    res["ranking"] = {
        "spearman": float(stats.spearmanr(Gp_, Gr_).statistic),
        "spearman_ci95": _boot_ci(lambda a, b: stats.spearmanr(a, b).statistic, Gp_, Gr_),
        "pearson": float(np.corrcoef(Gp_, Gr_)[0, 1]),
        "pearson_ci95": _boot_ci(lambda a, b: np.corrcoef(a, b)[0, 1], Gp_, Gr_),
    }
    q = max(1, len(Gp_) // 5)
    top = np.argsort(-Gp_)[:q]
    res["ranking"]["top_quintile_mean_realised_bits"] = float(Gr_[top].mean())
    res["ranking"]["overall_mean_realised_bits"] = float(Gr_.mean())
    res["ranking"]["top_quintile_capture_ratio"] = float(Gr_[top].mean() / max(Gr_.mean(), 1e-12))
    # calibration: quantile bins of predicted gain
    nb = int(min(5, max(2, len(Gp_) // 8)))
    edges = np.quantile(Gp_, np.linspace(0, 1, nb + 1))
    bins = []
    for b in range(nb):
        m = (Gp_ >= edges[b]) & (Gp_ <= edges[b + 1] if b == nb - 1 else Gp_ < edges[b + 1])
        if m.sum() < 3:
            continue
        smb = np.median(sm[ok][m])
        emp = float(gain(np.mean(e_[m] ** 2), smb ** 2))
        ci = _boot_ci(lambda ee: gain(np.mean(ee ** 2), smb ** 2), e_[m])
        bins.append({"n": int(m.sum()), "mean_predicted_bits": float(Gp_[m].mean()), "empirical_bits": emp,
                     "empirical_ci95": ci, "mean_predicted_sigma": float(sp_[m].mean()),
                     "rms_error": float(np.sqrt(np.mean(e_[m] ** 2)))})
    w = np.array([b["n"] for b in bins], float)
    mace = float(np.sum(w * np.abs([b["mean_predicted_bits"] - b["empirical_bits"] for b in bins])) / w.sum()) if bins else None
    res["calibration"] = {"bins": bins, "MACE_bits": mace,
                          "coverage_68": float(np.mean(np.abs(z_) <= 1.0)), "coverage_95": float(np.mean(np.abs(z_) <= 1.96)),
                          "expected_coverage": [0.683, 0.954],
                          "variance_ratio_mean_e2_over_mean_sigma2": float(np.mean(e_ ** 2) / np.mean(sp_ ** 2)),
                          "prediction_interval_note": "95 % interval for Δ = μ_pred ± 1.96·√(σ_pred² + σ_meas²)"}
    res["predictive_skill"] = {"rmse_model": float(np.sqrt(np.mean(e_ ** 2))),
                               "rmse_predict_zero": float(np.sqrt(np.mean(D["Y"][ok] ** 2))),
                               "r2_vs_zero": float(1 - np.mean(e_ ** 2) / np.mean(D["Y"][ok] ** 2))}
    supported = res["n_heldout"] >= MIN_TEST_N and used_folds >= MIN_FOLDS
    res["status"] = "evaluable" if supported else "not statistically supported"
    if not supported:
        res["reason"] = f"{res['n_heldout']} held-out predictions from {used_folds} folds (need ≥{MIN_TEST_N} from ≥{MIN_FOLDS})"
    cov_ok = abs(res["calibration"]["coverage_95"] - 0.954) <= 0.10 and abs(res["calibration"]["coverage_68"] - 0.683) <= 0.15
    res["calibration_verdict"] = ("not assessed (insufficient data)" if not supported else
                                  "calibrated within tolerance" if cov_ok and (mace is not None and mace <= 0.25) else
                                  "miscalibrated (see coverage/MACE)")
    res["per_feature"] = [{"feature_id": D["ids"][i], "field": D["fields"][i], "predicted_bits": float(Gp[i]),
                           "realised_bits": float(Gr[i]), "mu_pred": float(mu[i]), "sigma_pred": float(sp[i]),
                           "measured": float(D["Y"][i]), "measured_sigma": float(D["S"][i]), "z": float(z[i])}
                          for i in range(n) if ok[i]]
    return res


def heuristic_baseline(per_feature: list[dict], retro: dict) -> dict:
    """Ranking skill of the existing (heuristic, binary) EIG of the AFM action, on the same realised-gain metric."""
    if not retro:
        return {"status": "no heuristic retrospective data"}
    rows = {r["feature_id"]: r for f in retro.values() for r in f.get("rows", [])}
    pairs = [(rows[p["feature_id"]]["predicted_eig_afm_bits"], p["realised_bits"]) for p in per_feature if p["feature_id"] in rows]
    if len(pairs) < 8:
        return {"status": "too few overlapping features", "n": len(pairs)}
    a, b = np.array(pairs).T
    return {"n": len(pairs), "spearman": float(stats.spearmanr(a, b).statistic),
            "spearman_ci95": _boot_ci(lambda x, y: stats.spearmanr(x, y).statistic, a, b),
            "note": "heuristic binary EIG (engine.py) vs realised Δh information; heuristic, not calibrated"}


# ------------------------------------------------------------------------------------------------ experiments
EXPERIMENTS = [
    # (material, field filter, target, predictor sets {name: [predictors]}, hidden modality)
    ("brass", "main", "T", {"full": ["se", "bsd_sum", "bsd_composition", "bsd_height_estimate", "log_area"],
                            "strict (no AFM-calibrated channel)": ["se", "bsd_sum", "bsd_composition", "log_area"]}, "AFM"),
    ("polymer", "fine", "T", {"full": ["se", "bsd_sum", "bsd_composition", "bsd_height_estimate", "log_area"],
                              "strict (no AFM-calibrated channel)": ["se", "bsd_sum", "bsd_composition", "log_area"]}, "AFM (+FIRE)"),
    ("polymer", "broad", "T", {"strict (no AFM-calibrated channel)": ["se", "bsd_sum", "bsd_composition", "log_area"]}, "AFM (+FIRE)"),
    ("superconducting_wire", "field60", "T", {"strict": ["se", "eds_Nb", "eds_Cu", "eds_Sn", "log_area"]}, "AFM"),
    ("brass", "main", "C", {"strict": ["se", "bsd_sum", "bsd_composition", "log_area"]}, "EDS"),
]


def run_all(out_root: Path) -> dict:
    out_root = Path(out_root)
    results = {"framework": __doc__, "experiments": [], "pooled": {}}
    pooled = {"T": []}
    for mat, fld, tgt, psets, hidden in EXPERIMENTS:
        p = out_root / mat / "features.json"
        if not p.exists():
            continue
        F = [f for f in json.load(open(p, encoding="utf-8")) if f["field"] == fld]
        retro = json.load(open(out_root / mat / "retrospective_validation.json", encoding="utf-8")) \
            if (out_root / mat / "retrospective_validation.json").exists() else {}
        for pname, preds in psets.items():
            D = assemble(F, tgt, preds, mat)
            cv = crossvalidate(D) if D["n"] else {"status": "not statistically supported", "reason": "no usable features", "n": 0,
                                                    "excluded": D["excluded"]}
            exp = {"material": mat, "field": fld, "target": {"T": "surface geometry Δh (µm)", "C": "Cu Lα line-fraction difference"}[tgt],
                   "hidden_modality": hidden, "predictor_set": pname, **cv}
            if tgt == "T" and cv.get("per_feature"):
                exp["heuristic_eig_baseline"] = heuristic_baseline(cv["per_feature"], retro)
                if pname.startswith("strict"):
                    pooled["T"] += [dict(r, material=mat) for r in cv["per_feature"]]
            results["experiments"].append(exp)
    # pooled across materials (strict variants; each feature appears once) — ranking only, calibration per material
    P = pooled["T"]
    if len(P) >= 8:
        a = np.array([r["predicted_bits"] for r in P]); b = np.array([r["realised_bits"] for r in P])
        z = np.array([r["z"] for r in P])
        results["pooled"]["T_strict"] = {
            "n": len(P), "materials": sorted({r["material"] for r in P}),
            "spearman": float(stats.spearmanr(a, b).statistic),
            "spearman_ci95": _boot_ci(lambda x, y: stats.spearmanr(x, y).statistic, a, b),
            "coverage_68": float(np.mean(np.abs(z) <= 1)), "coverage_95": float(np.mean(np.abs(z) <= 1.96))}
    return results


def recommendation_quantities(out_root: Path) -> list[dict]:
    """Separate the quantities that the priority score combines (no new computation of results)."""
    rows = []
    for mat in ("brass", "polymer", "superconducting_wire"):
        p = out_root / mat / "recommendations.json"
        if not p.exists():
            continue
        F = {f["feature_id"]: f for f in json.load(open(out_root / mat / "features.json", encoding="utf-8"))}
        for r in json.load(open(p, encoding="utf-8")):
            f = F[r["feature_id"]]
            regs = [(k, c.get("registration_status"), c.get("registration_sigma_um")) for k, c in f["contrasts"].items()
                    if c.get("status") == "measured" and c.get("registration_sigma_um") not in (None,) and
                    isinstance(c.get("registration_sigma_um"), (int, float)) and np.isfinite(c.get("registration_sigma_um"))]
            worst = max(regs, key=lambda t: t[2]) if regs else (None, None, None)
            a = f.get("afm", {})
            rows.append({"material": mat, "rank": r["rank"], "feature_id": r["feature_id"],
                         "priority_score_heuristic": r["priority_score"],
                         "predicted_information_gain_bits_heuristic": r["expected_information_gain_bits"],
                         "target_of_action": r["uncertainty_targeted"], "detection_confidence": f.get("detection_confidence"),
                         "interpretation_entropy_bits": r["interpretation_entropy_bits"],
                         "measurement_uncertainty_afm_dh_um": a.get("height_difference_total_uncertainty_um"),
                         "registration_worst_channel": worst[0], "registration_status": worst[1],
                         "registration_sigma_um": worst[2],
                         "expected_cost_s": r.get("estimated_cost_s"), "cost_source": r.get("cost_source")})
    return rows


def _plots(results: dict, vdir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    exps = [e for e in results["experiments"] if e.get("calibration")]
    if not exps:
        return
    fig, axs = plt.subplots(2, len(exps), figsize=(4.2 * len(exps), 8), squeeze=False)
    for j, e in enumerate(exps):
        ax = axs[0, j]
        b = e["calibration"]["bins"]
        x = [q["mean_predicted_bits"] for q in b]
        y = [q["empirical_bits"] for q in b]
        lo = [q["empirical_bits"] - (q["empirical_ci95"][0] or q["empirical_bits"]) for q in b]
        hi = [(q["empirical_ci95"][1] or q["empirical_bits"]) - q["empirical_bits"] for q in b]
        m = max(max(x + y), 0.1) * 1.15
        ax.plot([0, m], [0, m], color="#666666", lw=1, ls="--")
        ax.errorbar(x, y, yerr=[lo, hi], fmt="o", color="#257de0", ms=7, capsize=3, mec="white")
        ax.set_xlim(0, m); ax.set_ylim(0, m)
        ax.set_xlabel("mean predicted gain (bits)"); ax.set_ylabel("empirical gain (bits)")
        ax.set_title(f"{e['material']} {e['field']} · {e['target'].split(' (')[0]}\n{e['predictor_set']}\n"
                     f"MACE {e['calibration']['MACE_bits']:.2f} bits · n={e['n_heldout']} · {e['status']}", fontsize=8, loc="left")
        ax.grid(color="#e6e6e6", lw=0.6)
        ax2 = axs[1, j]
        pf = e["per_feature"]
        ax2.scatter([r["predicted_bits"] for r in pf], [r["realised_bits"] for r in pf], s=16, color="#257de0", edgecolor="white", lw=0.6)
        ax2.set_xlabel("predicted gain (bits)"); ax2.set_ylabel("realised gain (bits)")
        rk = e["ranking"]
        ax2.set_title(f"Spearman {rk['spearman']:.2f} [{rk['spearman_ci95'][0] or float('nan'):.2f}, {rk['spearman_ci95'][1] or float('nan'):.2f}]"
                      f" · 95 % coverage {e['calibration']['coverage_95']:.2f}", fontsize=8, loc="left")
        ax2.grid(color="#e6e6e6", lw=0.6)
    fig.suptitle("Information-gain calibration — retrospective, spatially cross-validated (hidden modality revealed after prediction)",
                 x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(vdir / "eig_calibration.png", dpi=110)
    plt.close(fig)


def write_calibration(out_root) -> dict:
    import pandas as pd
    out_root = Path(out_root)
    vdir = out_root / "validation"
    vdir.mkdir(parents=True, exist_ok=True)
    res = run_all(out_root)
    with open(vdir / "eig_calibration.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str, ensure_ascii=False)
    pd.DataFrame(recommendation_quantities(out_root)).to_csv(vdir / "recommendation_quantities.csv", index=False)
    _plots(res, vdir)
    (vdir / "eig_calibration.md").write_text(_markdown(res), encoding="utf-8")
    return res


def _f(v, nd=2):
    return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.{nd}f}"


def _markdown(res: dict) -> str:
    L = ["# Information-gain calibration (generated by `python run.py --validate`)", "",
         "Retrospective validation with existing modalities: the hidden modality is withheld, the predictive model and the "
         "predicted gain are computed from other modalities only (training folds), then the hidden measurement is revealed. "
         "**This is not prospective validation with new experiments.** Method and leakage controls: "
         "`src/recommendations/calibration.py` docstring.", "",
         "| Material | Field | Target | Hidden | Predictors | n held-out | folds | Spearman [95 % CI] | MACE (bits) | 68 % / 95 % coverage | RMSE model vs zero | Status / verdict |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in res["experiments"]:
        rk, ca, ps = e.get("ranking", {}), e.get("calibration", {}), e.get("predictive_skill", {})
        ci = rk.get("spearman_ci95", [None, None])
        L.append(f"| {e['material']} | {e['field']} | {e['target']} | {e['hidden_modality']} | {e['predictor_set']} | "
                 f"{e.get('n_heldout', e.get('n', 0))} | {e.get('n_folds_used', '–')} | "
                 f"{_f(rk.get('spearman'))} [{_f(ci[0])}, {_f(ci[1])}] | {_f(ca.get('MACE_bits'))} | "
                 f"{_f(ca.get('coverage_68'))} / {_f(ca.get('coverage_95'))} | "
                 f"{_f(ps.get('rmse_model'), 4)} vs {_f(ps.get('rmse_predict_zero'), 4)} | "
                 f"{e['status']}; {e.get('calibration_verdict', e.get('reason', ''))} |")
    L += ["", "Heuristic EIG baseline (binary engine EIG of the AFM action vs the same realised metric):", ""]
    for e in res["experiments"]:
        hb = e.get("heuristic_eig_baseline")
        if hb and hb.get("spearman") is not None:
            L.append(f"- {e['material']} {e['field']} ({e['predictor_set']}): heuristic Spearman {hb['spearman']:.2f} "
                     f"[{_f(hb['spearman_ci95'][0])}, {_f(hb['spearman_ci95'][1])}], n = {hb['n']}")
    if res["pooled"].get("T_strict"):
        p = res["pooled"]["T_strict"]
        L += ["", f"Pooled (strict variants, {', '.join(p['materials'])}; n = {p['n']}): Spearman {p['spearman']:.2f} "
                  f"[{_f(p['spearman_ci95'][0])}, {_f(p['spearman_ci95'][1])}], coverage 68 % {p['coverage_68']:.2f}, 95 % {p['coverage_95']:.2f}."]
    L += ["", "Exclusions per experiment (leakage control / missing data):", ""]
    for e in res["experiments"]:
        L.append(f"- {e['material']} {e['field']} {e['target'].split(' (')[0]} ({e['predictor_set']}): {e.get('excluded')}")
    L += ["", "![calibration](eig_calibration.png)", "",
          "Interpretation rules: a high Spearman shows *ranking* skill only; *calibration* is claimed only where coverage "
          "and MACE are within tolerance **and** the statistical-support gate is met. The priority score in "
          "`recommendations.json` remains a heuristic ranking (its components are separated in `recommendation_quantities.csv`)."]
    return "\n".join(L)
