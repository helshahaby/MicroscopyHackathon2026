"""Measurement-noise model per imaging setting from held-out (by synthesis) tube residuals of ISOLATED tubes:
sd(d) = sqrt((a d)^2 + b^2), robust (MAD) per diameter bin, weighted least squares. -> models/meas_noise.json"""
import json, numpy as np, pandas as pd
from scipy.optimize import least_squares
tb = pd.read_csv("outputs/vision_cv_tubes.csv"); tb = tb[tb.true_d.notna() & ~tb.true_bundle.astype(bool)].copy()
tb["err"] = tb.d - tb.true_d
out = {}
for im, sub in tb.groupby("imaging"):
    bins = pd.qcut(sub.true_d, min(6, max(2, len(sub) // 25)), duplicates="drop")
    g = sub.groupby(bins, observed=True)
    dm = g.true_d.median().to_numpy(); sd = (g.err.apply(lambda x: 1.4826 * np.median(np.abs(x - np.median(x))))).to_numpy(); n = g.size().to_numpy()
    f = lambda p: (np.hypot(p[0] * dm, p[1]) - sd) * np.sqrt(n)
    r = least_squares(f, [0.03, 0.1], bounds=([0, 0.02], [0.5, 2]))
    out[im] = {"a": float(r.x[0]), "b": float(r.x[1]), "bins_d": dm.round(2).tolist(), "bins_sd": sd.round(3).tolist(), "n": int(len(sub))}
    print(im, out[im])
for k in out:  # every survey-class setting: measured 4-6 nm is bundle-confounded (16-46% off by > 1 nm), >= 6 nm is not
    if k.startswith("survey"):
        out[k]["min_d_evidence_nm"] = 6.0
json.dump(out, open("models/meas_noise.json", "w"), indent=1)
