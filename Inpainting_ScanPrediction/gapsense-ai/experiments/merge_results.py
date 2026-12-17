"""Merge benchmark case files (identical deterministic cases) into outputs/benchmark/all_cases.csv,
check that every method was scored on exactly the same (image, pattern, fraction) set, and write
summary tables + reliability-diagram data for the test split.

  python experiments/merge_results.py baselines laplace models
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import numpy as np
import pandas as pd


def main(tags):
    b = ROOT / "outputs" / "benchmark"
    df = pd.concat([pd.read_csv(b / f"{t}_cases.csv") for t in tags], ignore_index=True)
    df = df.drop_duplicates(["file", "pattern", "fraction", "method"], keep="last")
    key = ["file", "pattern", "fraction"]
    sets = {m: set(map(tuple, g[key].values)) for m, g in df.groupby("method")}
    ref = max(sets.values(), key=len)
    for m, s in sets.items():
        if s != ref:
            print(f"[warn] {m}: {len(s)} cases vs {len(ref)} (temporal models only have frames with a predecessor)")
    df.to_csv(b / "all_cases.csv", index=False)
    cols = [c for c in ["PSNR", "SSIM", "Pearson", "MSE", "gradient_Pearson", "spectrum_error", "distribution_distance",
                        "coverage_90", "miscalibration", "uncertainty_vs_error_Pearson", "grad_mag_ratio",
                        "hf_roughness_ratio"] if c in df]
    summ = df.groupby("method")[cols].mean().sort_values("PSNR", ascending=False)
    summ.to_csv(b / "summary_by_method.csv")
    df.pivot_table(index=["pattern", "fraction"], columns="method", values="PSNR").to_csv(b / "psnr_by_pattern_fraction.csv")
    df.pivot_table(index="sequence", columns="method", values="PSNR").to_csv(b / "psnr_by_sequence.csv")
    print(summ.round(4).to_string())
    # reliability diagram data
    rel = []
    for m, g in df.groupby("method"):
        if "cov_90" not in g or g["cov_90"].isna().all():
            continue
        for lv in (50, 68, 80, 90, 95):
            rel.append(dict(method=m, nominal=lv / 100, empirical=float(g[f"cov_{lv}"].mean())))
    if rel:
        (ROOT / "outputs" / "calibration").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rel).to_csv(ROOT / "outputs" / "calibration" / "reliability_test.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or ["baselines", "models"])
