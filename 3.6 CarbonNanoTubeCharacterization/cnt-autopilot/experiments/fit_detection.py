"""Detection probability vs diameter for ISOLATED tubes (bundled strands excluded: bundles are handled as censored
detections, not by inverse-probability weights). Uses the held-out-by-synthesis tube detections of train_vision.py.
-> models/detection.json"""
import glob, json, pickle
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
import importlib.util, sys
tb = pd.read_csv("outputs/vision_cv_tubes.csv")

def visible_len_px(pa, pb, n=512):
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

rows = []
for f in sorted(glob.glob("outputs/chunks/*.pkl")):
    meta = pickle.load(open(f, "rb"))["meta"]; dx_nm = meta["dx"] * 1e9
    vis = {}
    for t in meta["tubes"]:
        v = vis.setdefault(t["strand"], [t["outer_nm"], 0.0, t["bundle"] != 0]); v[1] += visible_len_px(t["pa"], t["pb"]) * dx_nm
    found = set(tb[tb.file == f.replace("\\", "/").split("/")[-1]].strand.astype(str))
    for s, (d, L, b) in vis.items():
        if L >= 15.0:
            rows.append({"imaging": meta["imaging"], "d": d, "bundle": b, "found": str(s) in found})
det = pd.DataFrame(rows); det.to_csv("outputs/detection_recall.csv", index=False)
curves = {}
for im, sub in det[~det.bundle].groupby("imaging"):
    lr = LogisticRegression(C=10.0).fit(np.c_[np.log(sub.d)], sub.found.astype(int))
    curves[im] = {"a": float(lr.intercept_[0]), "b": float(lr.coef_[0, 0]), "n": int(len(sub)), "isolated_only": True}
    bins = pd.cut(sub.d, [0, 1.5, 2.5, 4, 7, 11, 30])
    print(im, "isolated recall:", sub.groupby(bins, observed=True).found.agg(["mean", "count"]).round(2).values.tolist())
    print(im, "bundled recall:", round(det[det.bundle & (det.imaging == im)].found.mean(), 3), int((det.bundle & (det.imaging == im)).sum()))
json.dump(curves, open("models/detection.json", "w"), indent=1)
print(curves)
