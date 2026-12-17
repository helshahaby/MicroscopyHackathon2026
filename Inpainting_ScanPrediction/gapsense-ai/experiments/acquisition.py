"""Milestone 6: adaptive scanning experiments (test split only).

A) Within-frame closed loop: initial regular scan of 40 % of the lines -> reconstruct -> select new
   lines (strategy) -> reveal -> reconstruct, 4 rounds, until +10/20/30 % of the lines are spent.
   All strategies start from the same initial scan, use the same reconstructor and budget.

B) Next-frame line skipping on the unseen time-lapse (png_2020-06-04): frame 0 is a full scan;
   for every later frame the lines to scan are chosen BEFORE the frame is acquired, from past
   reconstructions only (prediction, uncertainty, temporal change, structure). The frame is then
   reconstructed from those lines; its reconstruction becomes the past for the next frame.
   Previous ground-truth frames are never used.

  python experiments/acquisition.py --part A
  python experiments/acquisition.py --part B --temporal-model outputs/models/sicm_temporal
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from gapsense.acquisition.planner import (PlannerInput, ScanSimulator, greedy_select, initial_rows,
                                          line_priority, run_loop)
from gapsense.data.catalog import load_catalog, load_image
from gapsense.evaluation.metrics import official_metrics
from gapsense.uncertainty.ensemble import Ensemble


def recon_fn(ens, prev=None):
    def f(measured, mask):
        o = ens.predict(measured, mask, prev=prev)
        return o["mean"], o["std"]
    return f


def part_a(ens, n_images, budgets, out):
    cat = load_catalog()
    test = cat[cat.split == "test"]
    keep = []
    per = max(1, n_images // test.sequence.nunique())
    for _, g in test.groupby("sequence"):
        keep += list(g.index[np.unique(np.linspace(0, len(g) - 1, min(len(g), per)).round().astype(int))])
    rows = test.loc[keep]
    strategies = ["random", "regular", "structure", "uncertainty", "uncertainty_structure"]
    recs, t0 = [], time.time()
    for i, r in enumerate(rows.itertuples()):
        gt = load_image(r)
        H = gt.shape[0]
        init = initial_rows(H, 0.4, "regular")
        init_missing = np.ones(gt.shape, bool)
        init_missing[init] = False
        for b in budgets:
            nb = int(round(b * H))
            for s in strategies:
                sim = ScanSimulator(gt)
                res = run_loop(sim, recon_fn(ens), s, init, nb, rounds=4, rng=np.random.default_rng(i))
                for k, h in enumerate(res.history):
                    full = official_metrics(gt, h["recon"], None)
                    on_init = official_metrics(gt, h["recon"], init_missing)
                    recs.append(dict(file=r.file, sequence=r.sequence, budget=b, strategy=s, round=k,
                                     lines_measured=h["lines"], frac_measured=h["lines"] / H,
                                     full_PSNR=full["PSNR"], full_SSIM=full["SSIM"], full_MSE=full["MSE"],
                                     initmiss_PSNR=on_init["PSNR"], initmiss_SSIM=on_init["SSIM"],
                                     initmiss_MSE=on_init["MSE"], lines_revealed=sim.lines_revealed))
        print(f"  A {i+1}/{len(rows)} ({time.time()-t0:.0f}s)", flush=True)
    df = pd.DataFrame(recs)
    df.to_csv(out / "acquisition_A.csv", index=False)
    fin = df.groupby(["file", "budget", "strategy"]).tail(1)
    print(fin.groupby(["budget", "strategy"])[["full_PSNR", "full_SSIM", "initmiss_PSNR"]].mean().round(3))
    return df


def next_frame_rows(strategy, H, n, t, rng, past, w_temp=1.0, w_struct=2.0, skeleton=0.5):
    """Lines to scan in frame t, decided before acquisition from past reconstructions only."""
    if strategy == "regular":                     # evenly spaced, phase rotates every frame
        step = H / n
        return sorted(set(np.clip(np.floor((t * 0.618 % 1) * step + step * np.arange(n)).astype(int), 0, H - 1)))
    if strategy == "random":
        return sorted(rng.choice(H, n, replace=False).tolist())
    # adaptive: a regular skeleton (keeps watching flat regions where new structure can appear)
    n_sk = int(round(skeleton * n))
    sk = next_frame_rows("regular", H, max(n_sk, 1), t, rng, past) if n_sk else []
    R1, S1 = past["recon"][0], past["std"][0]
    prev = (past["recon"][1],) if (strategy == "temporal" and len(past["recon"]) > 1) else ()
    inp = PlannerInput(np.full_like(R1, np.nan), frozenset(), R1, S1, prev)
    pr = line_priority(inp, w_var=1.0, w_max=0.5, w_struct=w_struct,
                       w_temp=w_temp if strategy == "temporal" else 0.0)["priority"]
    extra = greedy_select(pr, set(sk), n - len(set(sk)), suppress=1)
    return sorted(set(sk) | set(extra))


def part_b(ens, ens_t, budgets, out, sequence="png_2020-06-04"):
    cat = load_catalog()
    seq = cat[cat.sequence == sequence].sort_values("frame")
    frames = [load_image(r) for r in seq.itertuples()]
    recs = []
    variants = [("regular", "spatial"), ("random", "spatial"), ("adaptive", "spatial"), ("temporal", "spatial")]
    if ens_t is not None:
        variants += [("regular", "temporal_model"), ("temporal", "temporal_model")]
    for b in budgets:
        for strat, model in variants:
            rng = np.random.default_rng(0)
            past = {"recon": [frames[0]], "std": [np.zeros_like(frames[0])]}    # frame 0: full scan
            for t in range(1, len(frames)):
                gt = frames[t]
                H = gt.shape[0]
                rows = next_frame_rows(strat, H, int(round(b * H)), t, rng, past)
                sim = ScanSimulator(gt)
                measured = np.full(gt.shape, np.nan)
                for r, v in sim.measure(rows).items():
                    measured[r] = v
                mask = np.isnan(measured)
                if model == "temporal_model":
                    o = ens_t.predict(np.nan_to_num(measured), mask, prev=past["recon"][0])
                else:
                    o = ens.predict(np.nan_to_num(measured), mask)
                m = official_metrics(gt, o["mean"], mask, o["std"])
                f = official_metrics(gt, o["mean"], None)
                recs.append(dict(budget=b, strategy=strat, model=model, frame=t, lines=len(rows),
                                 PSNR=m["PSNR"], SSIM=m["SSIM"], Pearson=m["Pearson"], MSE=m["MSE"],
                                 coverage_90=m["coverage_90"], full_PSNR=f["PSNR"], full_SSIM=f["SSIM"]))
                past["recon"] = [o["mean"]] + past["recon"][:1]
                past["std"] = [o["std"]] + past["std"][:1]
            print(f"  B budget {b} {strat}/{model} done", flush=True)
    df = pd.DataFrame(recs)
    df.to_csv(out / "acquisition_B.csv", index=False)
    print(df.groupby(["budget", "model", "strategy"])[["full_PSNR", "full_SSIM", "PSNR"]].mean().round(3))
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="A")
    ap.add_argument("--model", default="outputs/models/sicm_ensemble")
    ap.add_argument("--temporal-model", default=None)
    ap.add_argument("--n-images", type=int, default=21)
    a = ap.parse_args(argv)
    out = ROOT / "outputs" / "acquisition"
    out.mkdir(parents=True, exist_ok=True)
    ens = Ensemble.from_dir(ROOT / a.model)
    if a.part == "A":
        part_a(ens, a.n_images, [0.1, 0.2, 0.3], out)
    else:
        ens_t = Ensemble.from_dir(ROOT / a.temporal_model) if a.temporal_model else None
        part_b(ens, ens_t, [0.3, 0.4, 0.5, 0.6], out)


if __name__ == "__main__":
    main()
