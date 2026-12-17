"""Submission CSV in the official format and a format validator (mirrors the organisers' automatic check:
one row per test id, no duplicates/missing, numeric values, optional sigma columns positive)."""
import csv, math
from pathlib import Path
from .data import setup_data

COLS = ["id", "theta", "eps", "w0w1", "theta_sigma", "eps_sigma", "w0w1_sigma"]


def write(preds, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for pid in sorted(preds):
            p = preds[pid]
            w.writerow([pid, f"{p['theta']:.3f}", f"{p['eps']:.2f}", f"{p['w0w1']:.2f}",
                        f"{p['theta_sigma']:.4f}", f"{p['eps_sigma']:.3f}", f"{p['w0w1_sigma']:.3f}"])


def validate(path, split="test"):
    setup_data()
    import cascade_hunters as ch
    want = set(ch.pseudo_ids(split))
    with open(path) as f:
        r = csv.DictReader(f)
        assert r.fieldnames[:4] == COLS[:4], f"header {r.fieldnames}"
        rows = list(r)
    ids = [x["id"] for x in rows]
    errs = []
    if len(ids) != len(set(ids)):
        errs.append("duplicated ids")
    if set(ids) != want:
        errs.append(f"missing {len(want - set(ids))}, unknown {len(set(ids) - want)}")
    for x in rows:
        for c in COLS[1:]:
            if c in x and x[c] != "":
                v = float(x[c])
                if not math.isfinite(v) or (c.endswith("sigma") and v <= 0):
                    errs.append(f"{x['id']}: bad {c}={x[c]}")
    return dict(n=len(rows), ok=not errs, errors=errs[:10])
