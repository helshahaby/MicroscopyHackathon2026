"""STEM track on SYNTHETIC lattices (no real STEM data in the official dataset).

Compares linear / Navier-Stokes / U-Net without Fourier loss / U-Net with Fourier loss on a held-out
synthetic test set (seed 3) for line and pixel masks. Reports official metrics + lattice
preservation (spacing error, orientation error, Bragg-peak intensity ratio).

  python experiments/stem_synthetic.py --model fft=outputs/models/stem_fft --model nofft=outputs/models/stem_nofft
"""
from __future__ import annotations

import argparse
import zlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from gapsense.data.synthetic_stem import make_set
from gapsense.evaluation.metrics import evaluate_case, lattice_metrics
from gapsense.masking.masks import make_mask
from gapsense.models.baselines import BASELINES


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=[])
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args(argv)
    imgs, metas = make_set(a.n, 256, seed=3)
    sys.path.insert(0, str(ROOT / "experiments"))
    from benchmark import load_models
    models = load_models(a.model)
    recs = []
    for i, (gt, meta) in enumerate(zip(imgs, metas)):
        gt = gt.astype(np.float64)
        for pat in ("random_lines", "regular_lines", "random_pixels", "irregular"):
            for f in (0.4, 0.6):
                m = make_mask(gt.shape, pat, f, seed=50_000 + 100 * i + int(f * 10) + zlib.crc32(pat.encode()) % 7)
                outs = {b: (BASELINES[b](np.where(m, 0, gt), m), None) for b in ("linear", "navier_stokes")}
                for k, ens in models.items():
                    o = ens.predict(np.where(m, 0, gt), m)
                    outs[k] = (o["mean"], o["std"])
                for k, (rec, std) in outs.items():
                    recs.append(dict(image=i, lattice=meta["lattice"], spacing=meta["spacing_px"], pattern=pat,
                                     fraction=f, method=k, **evaluate_case(gt, rec, m, std), **lattice_metrics(gt, rec)))
        if i % 10 == 0:
            print(f"  {i+1}/{a.n}", flush=True)
    df = pd.DataFrame(recs)
    out = ROOT / "outputs" / "stem"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "stem_synthetic_cases.csv", index=False)
    cols = ["PSNR", "SSIM", "Pearson", "spectrum_error", "lattice_spacing_err_pct", "lattice_angle_err_deg",
            "bragg_intensity_ratio"] + (["coverage_90"] if models else [])
    print(df.groupby("method")[cols].mean().round(4).to_string())
    print(df.groupby(["pattern", "method"])[["PSNR", "bragg_intensity_ratio"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
