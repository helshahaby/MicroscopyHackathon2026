"""Stage 4: validate zoom-frame diameter estimation against truth on the TRAINING calibration set."""
import glob, json, sys, time
import numpy as np, pandas as pd
from cnt_autopilot.vision.zoom import measure_frame
from cnt_autopilot.evaluation.matching import match
pat = sys.argv[1] if len(sys.argv) > 1 else "outputs/calib/*_zoom*.npz"
rows, nfp, ntrue = [], 0, 0
w0 = time.time()
for f in sorted(glob.glob(pat)):
    z = np.load(f); m = json.loads(str(z["meta"])); dx_nm = m["dx"] * 1e9
    tubes = measure_frame(z["image"].astype(np.float32), m["dx"])
    strands = {t["strand"] for t in m["tubes"]}; ntrue += len(strands)
    for t in tubes:
        tr = match(t.p0, t.p1, m["tubes"], dx_nm)
        rows.append({"file": f.split("/")[-1].split("\\")[-1], "sid": m["sid"], "imaging": m["imaging"], "d_raw": t.d_raw_nm, "inner": t.inner_nm,
                     "len": t.length_nm, "conf": t.confidence, "snr": t.snr, "flags": ",".join(t.flags), "spread": t.spread_nm,
                     "true_d": tr["outer_nm"] if tr else np.nan, "true_walls": len(tr["walls"]) if tr else 0,
                     "true_bundle": (tr["bundle"] != 0) if tr else None, "strand": str(tr["strand"]) if tr else ""})
df = pd.DataFrame(rows); df.to_csv("outputs/zoom_validation.csv", index=False)
print(f"{len(df)} measured tubes from {ntrue} true strands-in-view; wall {time.time()-w0:.0f}s")
df["err"] = df.d_raw - df.true_d; df["rel"] = df.err / df.true_d
print("unmatched (false positives):", df.true_d.isna().sum())
g = df.dropna(subset=["true_d"])
for key, sub in g.groupby(["imaging", "true_bundle"]):
    print(key, f"n={len(sub)} bias={sub.err.median():+.3f}nm  MAD={np.median(np.abs(sub.err - sub.err.median())):.3f}nm  rel-bias={sub.rel.median():+.3f}  |rel|>20%: {(sub.rel.abs()>0.2).mean():.2f}")
