"""Fit the post-hoc uncertainty scale on the VALIDATION split (never test).

  python experiments/calibrate.py --model outputs/models/sicm_ensemble
Writes <model>/calibration.json with the scale and validation coverage before/after.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np

from gapsense.data.catalog import load_catalog, load_image
from gapsense.masking.masks import PATTERNS, make_mask
from gapsense.uncertainty.calibration import coverage_curve, fit_scale
from gapsense.uncertainty.ensemble import Ensemble
from prepare_data import case_seed


def collect(ens, rows, cat, fracs=(0.2, 0.4, 0.6, 0.8), max_px=4000, seed=0):
    rng = np.random.default_rng(seed)
    key = {(r.sequence, r.frame): r for r in cat.itertuples()}
    E, S = [], []
    for r in rows.itertuples():
        gt = load_image(r)
        prev = None
        if ens.n_prev:
            p = key.get((r.sequence, r.frame - 1))
            if p is None or not r.temporal:
                continue
            prev = load_image(p)
        rngv = gt.max() - gt.min()
        for pat in PATTERNS:
            for f in fracs:
                m = make_mask(gt.shape, pat, f, seed=case_seed(r.file, pat, f) + 77)
                o = ens.predict(np.where(m, 0, gt), m, prev=prev)
                e = np.abs(o["mean"] - gt)[m] / rngv
                s = o["std_raw"][m] / rngv
                idx = rng.choice(e.size, min(max_px, e.size), replace=False)
                E.append(e[idx]); S.append(s[idx])
    return np.concatenate(E), np.concatenate(S)


def collect_stem(ens, fracs=(0.2, 0.4, 0.6, 0.8), max_px=4000, seed=0):
    """Synthetic-STEM validation set (seed 2, same generator as training, disjoint seed)."""
    from gapsense.data.synthetic_stem import make_set
    rng = np.random.default_rng(seed)
    imgs, _ = make_set(24, 256, seed=2)
    E, S = [], []
    for i, gt in enumerate(imgs.astype(np.float64)):
        rngv = gt.max() - gt.min()
        for j, pat in enumerate(PATTERNS):
            for f in fracs:
                m = make_mask(gt.shape, pat, f, seed=90_000 + 1000 * i + 10 * j + int(10 * f))
                o = ens.predict(np.where(m, 0, gt), m)
                e = np.abs(o["mean"] - gt)[m] / rngv
                s = o["std_raw"][m] / rngv
                idx = rng.choice(e.size, min(max_px, e.size), replace=False)
                E.append(e[idx]); S.append(s[idx])
    return np.concatenate(E), np.concatenate(S)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pattern", default="member_*.pt", help="e.g. member_0.pt for a single member")
    ap.add_argument("--stem", action="store_true", help="calibrate on the synthetic-STEM validation set")
    a = ap.parse_args(argv)
    d = ROOT / a.model
    ens = Ensemble.from_dir(d, pattern=a.pattern, use_calibration=False)
    if a.stem:
        e, s = collect_stem(ens)
    else:
        cat = load_catalog()
        e, s = collect(ens, cat[cat.split == "val"], cat)
    scale = fit_scale(e, s, 0.90)
    lv, before, _ = coverage_curve(e, s)
    _, after, _ = coverage_curve(e, s * scale)
    res = dict(scale=scale, n_pixels=int(e.size), split="val", levels=lv.tolist(),
               coverage_before=before.tolist(), coverage_after=after.tolist(),
               cov90_before=float(np.mean(e <= 1.645 * s)), cov90_after=float(np.mean(e <= 1.645 * s * scale)))
    name = "calibration.json" if "*" in a.pattern else f"calibration_{Path(a.pattern).stem}.json"
    res["members"] = len(ens.members)
    (d / name).write_text(json.dumps(res, indent=1))
    print(f"scale={scale:.3f}  val coverage90 {res['cov90_before']:.3f} -> {res['cov90_after']:.3f}")


if __name__ == "__main__":
    main()
