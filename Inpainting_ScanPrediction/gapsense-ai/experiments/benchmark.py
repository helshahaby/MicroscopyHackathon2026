"""Benchmark every method on IDENTICAL test images and masks (deterministic per-case seeds).

  python experiments/benchmark.py --methods nearest,linear,telea,navier_stokes \
         --model ensemble=outputs/models/sicm_ensemble --model unet=outputs/models/sicm_ensemble:member_0.pt

Metrics: official starter-kit compute_metrics on the original intensity scale, missing pixels only,
+ calibration (models with uncertainty) + texture statistics. One CSV row per
(image, pattern, fraction, method) -> outputs/benchmark/<tag>_cases.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np
import pandas as pd

from gapsense.data.catalog import load_catalog, load_image
from gapsense.evaluation.metrics import evaluate_case, texture_metrics
from gapsense.masking.masks import FRACTIONS, PATTERNS, make_mask
from gapsense.models.baselines import BASELINES
from prepare_data import case_seed


def load_models(specs):
    """name=dir           all members, calibrated (dir/calibration.json)
       name=dir:raw       all members, no calibration
       name=dir:member_0.pt   single member, calibrated with dir/calibration_member_0.json if present"""
    import json
    from gapsense.uncertainty.ensemble import Ensemble
    models = {}
    for s in specs:
        name, rest = s.split("=", 1)
        d, _, pat = rest.partition(":")
        if pat == "raw":
            models[name] = Ensemble.from_dir(ROOT / d, use_calibration=False)
        elif pat:
            ens = Ensemble.from_dir(ROOT / d, pattern=pat, use_calibration=False)
            cal = ROOT / d / f"calibration_{Path(pat).stem}.json"
            if cal.exists():
                ens.scale = json.loads(cal.read_text())["scale"]
            models[name] = ens
        else:
            models[name] = Ensemble.from_dir(ROOT / d)
    return models


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="nearest,linear,telea,navier_stokes")
    ap.add_argument("--model", action="append", default=[])
    ap.add_argument("--split", default="test")
    ap.add_argument("--patterns", default=",".join(PATTERNS))
    ap.add_argument("--fractions", default=",".join(map(str, FRACTIONS)))
    ap.add_argument("--max-per-sequence", type=int, default=0, help="0 = all frames")
    ap.add_argument("--tag", default="main")
    a = ap.parse_args(argv)

    cat = load_catalog()
    rows = cat[cat.split == a.split]
    if a.max_per_sequence:
        keep = []
        for _, g in rows.groupby("sequence"):
            keep += list(g.index[np.unique(np.linspace(0, len(g) - 1, min(len(g), a.max_per_sequence)).round().astype(int))])
        rows = rows.loc[keep]
    patterns = a.patterns.split(",")
    fracs = [float(f) for f in a.fractions.split(",")]
    methods = [m for m in a.methods.split(",") if m]
    models = load_models(a.model) if a.model else {}
    key = {(r.sequence, r.frame): r for r in cat.itertuples()}

    out_dir = ROOT / "outputs" / "benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    recs, t0 = [], time.time()
    timing = {}
    for i, r in enumerate(rows.itertuples()):
        gt = load_image(r)
        prev_row = key.get((r.sequence, r.frame - 1)) if r.temporal else None
        prev = load_image(prev_row) if prev_row is not None else None
        for p in patterns:
            for f in fracs:
                mask = make_mask(gt.shape, p, f, seed=case_seed(r.file, p, f))
                base = dict(file=r.file, sequence=r.sequence, frame=r.frame, pattern=p, fraction=f,
                            missing_fraction_actual=float(mask.mean()))
                for m in methods:
                    t = time.time()
                    rec = BASELINES[m](np.where(mask, 0, gt), mask)
                    timing[m] = timing.get(m, 0) + time.time() - t
                    assert np.array_equal(rec[~mask], gt[~mask]), f"{m} changed measured pixels"
                    recs.append({**base, "method": m, **evaluate_case(gt, rec, mask), **texture_metrics(gt, rec, mask)})
                for name, ens in models.items():
                    if ens.n_prev and prev is None:
                        continue
                    t = time.time()
                    out = ens.predict(np.where(mask, 0, gt), mask, prev=prev)
                    timing[name] = timing.get(name, 0) + time.time() - t
                    assert np.array_equal(out["mean"][~mask], gt[~mask]), f"{name} changed measured pixels"
                    recs.append({**base, "method": name, **evaluate_case(gt, out["mean"], mask, out["std"]),
                                 **texture_metrics(gt, out["mean"], mask),
                                 "std_mean_rel": float(out["std"][mask].mean() / (gt.max() - gt.min())),
                                 "epistemic_frac": float(np.mean(out["epistemic_std"][mask] ** 2) /
                                                         max(np.mean(out["std_raw"][mask] ** 2), 1e-30))})
        if i % 10 == 0:
            print(f"  {i+1}/{len(rows)} images, {len(recs)} rows, {time.time()-t0:.0f}s", flush=True)
    df = pd.DataFrame(recs)
    df.to_csv(out_dir / f"{a.tag}_cases.csv", index=False)
    summ = df.groupby(["method"])[["MSE", "PSNR", "SSIM", "Pearson", "gradient_Pearson", "spectrum_error"]].mean()
    print(summ.to_string())
    print("seconds per method:", {k: round(v, 1) for k, v in timing.items()})
    print(f"-> {out_dir / (a.tag + '_cases.csv')}")


if __name__ == "__main__":
    main()
