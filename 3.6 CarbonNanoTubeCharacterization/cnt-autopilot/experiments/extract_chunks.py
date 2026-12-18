"""Chunk-level training data for the vision model, from the TRAINING calibration frames only.

Label: the chunk's axis matches a true segment (parallel, overlapping, within its radius) AND its raw diameter is
within tolerance of (true outer + 0.34 nm, the simulated solid's extent) -> 1, else 0.
Target for calibration: log(true_outer / d_raw) on matched chunks.
"""
import glob, json, pickle, sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
from cnt_autopilot.vision.measure import candidate_chunks, FEATURES
from cnt_autopilot.evaluation.matching import match

def one(f):
    """Candidates of one frame (reused from outputs/chunks if already extracted: incremental), with labels."""
    pk = Path("outputs/chunks") / f.replace("\\", "/").split("/")[-1].replace(".npz", ".pkl")
    if pk.exists():
        d = pickle.load(open(pk, "rb")); chunks, m = d["chunks"], d["meta"]
    else:
        z = np.load(f); m = json.loads(str(z["meta"]))
        chunks, _ = candidate_chunks(z["image"].astype(np.float32), m["dx"])
        pk.parent.mkdir(exist_ok=True)
        with open(pk, "wb") as fh:
            pickle.dump({"chunks": chunks, "meta": m}, fh)
    dx_nm = m["dx"] * 1e9
    rows = []
    for k, c in enumerate(chunks):
        p0, p1 = c.ends()
        tr = match(p0, p1, m["tubes"], dx_nm, tol_nm=1.0)
        true_d = tr["outer_nm"] if tr else np.nan
        good = bool(tr is not None and abs(c.d_nm - (true_d + 0.34)) < 0.15 * true_d + 0.35)
        rows.append({**c.feats, "idx": k, "file": f.replace("\\", "/").split("/")[-1], "sid": m["sid"], "imaging": m["imaging"], "true_d": true_d,
                     "true_bundle": (tr["bundle"] != 0) if tr else False, "true_walls": len(tr["walls"]) if tr else 0,
                     "strand": str(tr["strand"]) if tr else "", "offset_nm": tr["offset_nm"] if tr else np.nan, "label": int(good)})
    return rows

if __name__ == "__main__":
    files = sorted(glob.glob("outputs/calib/*.npz"))
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as pool:
        rows = [r for rs in pool.imap_unordered(one, files, chunksize=4) for r in rs]
    df = pd.DataFrame(rows); df.to_csv("outputs/chunks_train.csv", index=False)
    print(len(files), "frames ->", len(df), "chunks;", df.label.mean().round(3), "positive")
    print(df.groupby("imaging").label.agg(["count", "mean"]))
