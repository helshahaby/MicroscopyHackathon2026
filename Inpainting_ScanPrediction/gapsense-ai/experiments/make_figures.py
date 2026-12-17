"""Publication figures from the experiment outputs -> reports/figures/*.png
Every figure is drawn from CSVs written by the experiments (no hand-entered numbers).

  python experiments/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG = ROOT / "reports" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MC = {"ensemble": "#257de0", "unet": "#f47230", "temporal": "#00b894", "temporal_m0": "#00b894",
      "laplace": "#6a4ce2", "linear": "#666666", "navier_stokes": "#9c9c9c", "telea": "#b8b8b8",
      "nearest": "#cfcfcf", "ensemble_raw": "#8fbcf0", "unet_nograd": "#ec4647", "unet_pngonly": "#f2a600"}
SC = {"random": "#9c9c9c", "regular": "#666666", "structure": "#ee7fac", "uncertainty": "#f47230",
      "uncertainty_structure": "#257de0", "adaptive": "#f2a600", "temporal": "#00b894"}
LABEL = {"ensemble": "deep ensemble (5)", "unet": "single U-Net", "laplace": "Laplace", "linear": "linear",
         "navier_stokes": "Navier-Stokes", "telea": "Telea", "nearest": "nearest", "temporal": "temporal ensemble (3)",
         "uncertainty_structure": "uncertainty + structure"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "figure.dpi": 150, "savefig.bbox": "tight", "lines.linewidth": 2})


def load(p):
    p = ROOT / p
    return pd.read_csv(p) if p.exists() else None


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print("  ->", name)


def show(ax, a, title, cmap="gray", vmin=None, vmax=None):
    if vmin is None:
        vmin, vmax = np.nanpercentile(a, [0.5, 99.5])
    ax.imshow(a, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title, fontsize=8, color=INK)
    ax.axis("off")


def fig_dataset():
    from gapsense.data.catalog import load_catalog, load_image
    cat = load_catalog()
    seqs = cat.drop_duplicates("sequence").sort_values(["split", "sequence"])
    seqs = pd.concat([g.head(4) for _, g in seqs.groupby("split")])
    fig, axes = plt.subplots(2, (len(seqs) + 1) // 2, figsize=(14, 5.4))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), seqs.iterrows()):
        n = int((cat.sequence == r.sequence).sum())
        show(ax, load_image(r), f"{r.split}: {r.sequence}\n{r.stored_shape} {r['dtype']}, n={n}")
    fig.suptitle("Zenodo 24306933: SICM topography; splits by sequence/session", color=INK)
    save(fig, "fig1_dataset.png")


def fig_masks():
    from gapsense.data.catalog import load_catalog, load_image
    from gapsense.masking.masks import PATTERNS, make_mask
    cat = load_catalog()
    a = load_image(cat[cat.split == "test"].iloc[50])
    fig, axes = plt.subplots(1, len(PATTERNS), figsize=(16, 2.6))
    for ax, p in zip(axes, PATTERNS):
        m = make_mask(a.shape, p, 0.6, seed=0)
        show(ax, np.where(m, np.nan, a), f"{p}\n{100*m.mean():.0f} % missing")
    save(fig, "fig2_masks.png")


def fig_benchmark(df):
    methods = [m for m in ["nearest", "telea", "navier_stokes", "linear", "laplace", "unet", "ensemble"] if m in df.method.unique()]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for m in methods:
        g = df[df.method == m].groupby("fraction")
        axes[0].plot(g.PSNR.mean().index, g.PSNR.mean().values, marker="o", ms=4, color=MC[m], label=LABEL.get(m, m))
        axes[1].plot(g.SSIM.mean().index, g.SSIM.mean().values, marker="o", ms=4, color=MC[m], label=LABEL.get(m, m))
    axes[0].set(xlabel="missing fraction", ylabel="PSNR on missing pixels (dB)", title="Accuracy vs missing fraction")
    axes[1].set(xlabel="missing fraction", ylabel="SSIM on missing pixels", title="Structure vs missing fraction")
    axes[0].legend(fontsize=7, ncol=2)
    # delta vs best classical per pattern x fraction
    if "ensemble" in df.method.unique():
        p = df.pivot_table(index=["pattern", "fraction"], columns="method", values="PSNR")
        best = p[[c for c in ["linear", "laplace", "navier_stokes", "telea", "nearest"] if c in p]].max(axis=1)
        d = (p["ensemble"] - best).unstack("fraction")
        lim = np.nanmax(np.abs(d.values))
        im = axes[2].imshow(d.values, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
        axes[2].set_xticks(range(d.shape[1]), [f"{c:.0%}" for c in d.columns])
        axes[2].set_yticks(range(d.shape[0]), d.index)
        for i in range(d.shape[0]):
            for j in range(d.shape[1]):
                axes[2].text(j, i, f"{d.values[i, j]:+.2f}", ha="center", va="center", fontsize=7, color=INK)
        axes[2].grid(False)
        axes[2].set_title("Ensemble − best classical method (dB, per cell)")
        fig.colorbar(im, ax=axes[2], shrink=0.8)
    save(fig, "fig3_benchmark.png")


def fig_patterns(df):
    methods = [m for m in ["linear", "laplace", "unet", "ensemble"] if m in df.method.unique()]
    g = df[df.fraction == 0.6].groupby(["pattern", "method"]).PSNR.mean().unstack()[methods]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    w = 0.8 / len(methods)
    for i, m in enumerate(methods):
        ax.bar(np.arange(len(g)) + i * w, g[m], w * 0.92, color=MC[m], label=LABEL.get(m, m))
    ax.set_xticks(np.arange(len(g)) + 0.4 - w / 2, g.index)
    ax.set(ylabel="PSNR missing pixels (dB)", title="Effect of the skipping pattern at 60 % missing (test)")
    ax.set_ylim(g.values.min() - 3, g.values.max() + 1.5)
    ax.legend(ncol=4, fontsize=8)
    save(fig, "fig4_patterns.png")


def fig_calibration(df):
    rel = load("outputs/calibration/reliability_test.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    if rel is not None:
        axes[0].plot([0, 1], [0, 1], ls="--", color=INK2, lw=1, label="ideal")
        for m in [x for x in ["ensemble", "ensemble_raw", "unet", "temporal"] if x in rel.method.unique()]:
            g = rel[rel.method == m]
            lab = {"ensemble": "ensemble, calibrated", "ensemble_raw": "ensemble, raw", "unet": "single U-Net, calibrated",
                   "temporal": "temporal ensemble"}[m]
            axes[0].plot(g.nominal, g.empirical, marker="o", ms=4, color=MC[m], label=lab)
        axes[0].set(xlabel="nominal coverage", ylabel="empirical coverage (test, missing pixels)",
                    title="Reliability of Gaussian prediction intervals", xlim=(0.4, 1), ylim=(0.4, 1))
        axes[0].legend(fontsize=7)
    if "ensemble" in df.method.unique():
        e = df[df.method == "ensemble"]
        g = e.groupby("fraction")[["coverage_90"]].mean()
        axes[1].plot(g.index, g.coverage_90, marker="o", color=MC["ensemble"], label="coverage of 90 % interval")
        axes[1].axhline(0.9, ls="--", color=INK2, lw=1)
        g2 = e.groupby("pattern").coverage_90.mean()
        axes[1].set(xlabel="missing fraction", ylabel="coverage 90 %", title="Coverage by missing fraction (ensemble)",
                    ylim=(0.6, 1.0))
        axes[2].barh(g2.index, g2.values, color=MC["ensemble"], height=0.6)
        axes[2].axvline(0.9, ls="--", color=INK2, lw=1)
        axes[2].set(xlabel="coverage of 90 % interval", title="Coverage by pattern (ensemble)", xlim=(0.5, 1))
    save(fig, "fig5_calibration.png")


def fig_examples():
    from gapsense.data.catalog import load_catalog, load_image
    from gapsense.masking.masks import make_mask
    from gapsense.models.baselines import laplace
    from gapsense.uncertainty.ensemble import Ensemble
    d = ROOT / "outputs" / "models" / "sicm_ensemble"
    if not list(d.glob("member_*.pt")):
        return
    ens = Ensemble.from_dir(d)
    cat = load_catalog()
    test = cat[cat.split == "test"]
    picks = [(test[test.sequence == "png_2020-06-04"].iloc[20], "random_lines", 0.6),
             (test[test.sequence == "num256"].iloc[5], "mixed", 0.4),
             (test[test.sequence == "num200_b"].iloc[10], "block_lines", 0.4)]
    fig, axes = plt.subplots(3, 6, figsize=(16, 8))
    for row, (r, pat, f) in zip(axes, picks):
        gt = load_image(r)
        m = make_mask(gt.shape, pat, f, seed=1)
        o = ens.predict(np.where(m, 0, gt), m)
        lp = laplace(np.where(m, 0, gt), m)
        lo, hi = np.percentile(gt, [0.5, 99.5])
        err = np.abs(o["mean"] - gt)
        emax = np.percentile(err[m], 99)
        rng_ = gt.max() - gt.min()
        psnr = lambda x: 10 * np.log10(rng_ ** 2 / np.mean((x - gt)[m] ** 2))
        show(row[0], gt, f"ground truth (eval only)\n{r.sequence}", vmin=lo, vmax=hi)
        show(row[1], np.where(m, np.nan, gt), f"observed: {pat} {int(f*100)} %", vmin=lo, vmax=hi)
        show(row[2], lp, f"Laplace  {psnr(lp):.2f} dB", vmin=lo, vmax=hi)
        show(row[3], o["mean"], f"ensemble  {psnr(o['mean']):.2f} dB", vmin=lo, vmax=hi)
        show(row[4], err, "|error| ensemble", cmap="inferno", vmin=0, vmax=emax)
        show(row[5], o["std"], "predictive std (calibrated)", cmap="inferno", vmin=0, vmax=emax / 1.645)
    save(fig, "fig6_examples.png")


def fig_acquisition():
    A = load("outputs/acquisition/acquisition_A.csv")
    B = load("outputs/acquisition/acquisition_B.csv")
    if A is not None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        b = A[A.budget == A.budget.max()]
        for s, g in b.groupby("strategy"):
            gg = g.groupby("round")[["frac_measured", "full_PSNR"]].mean()
            axes[0].plot(gg.frac_measured, gg.full_PSNR, marker="o", ms=4, color=SC[s], label=LABEL.get(s, s))
        axes[0].set(xlabel="fraction of scan lines measured", ylabel="whole-image PSNR (dB)",
                    title="Closed-loop acquisition from a 40 % regular scan (test)")
        axes[0].legend(fontsize=7)
        fin = A.groupby(["file", "budget", "strategy"]).tail(1).groupby(["budget", "strategy"]).full_PSNR.mean().unstack()
        order = [s for s in ["random", "regular", "structure", "uncertainty", "uncertainty_structure"] if s in fin]
        w = 0.8 / len(order)
        for i, s in enumerate(order):
            axes[1].bar(np.arange(len(fin)) + i * w, fin[s], w * 0.92, color=SC[s], label=LABEL.get(s, s))
        axes[1].set_xticks(np.arange(len(fin)) + 0.4 - w / 2, [f"+{b:.0%} lines" for b in fin.index])
        axes[1].set_ylim(fin.values.min() - 2, fin.values.max() + 1)
        axes[1].set(ylabel="final whole-image PSNR (dB)", title="Equal extra budget, different strategies")
        save(fig, "fig7_acquisition_A.png")
    if B is not None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for (s, m), g in B.groupby(["strategy", "model"]):
            gg = g.groupby("budget").full_PSNR.mean()
            axes[0].plot(gg.index, gg.values, marker="o", ms=4, color=SC[s], ls="--" if m == "temporal_model" else "-",
                         label=f"{s} ({'temporal model' if m == 'temporal_model' else 'spatial model'})")
        axes[0].set(xlabel="fraction of lines scanned per frame", ylabel="whole-image PSNR (dB)",
                    title="Next-frame line skipping, unseen time-lapse")
        axes[0].legend(fontsize=7)
        bb = B[B.budget == 0.3]
        for (s, m), g in bb.groupby(["strategy", "model"]):
            if s in ("regular", "temporal"):
                axes[1].plot(g.frame, g.full_PSNR, color=SC[s], lw=1.5, ls="--" if m == "temporal_model" else "-",
                             label=f"{s} ({'temporal' if m == 'temporal_model' else 'spatial'} model)")
        axes[1].set(xlabel="frame (≈8 min apart)", ylabel="whole-image PSNR (dB)", title="Per frame at 30 % of lines")
        axes[1].legend(fontsize=7)
        save(fig, "fig8_acquisition_B.png")


def fig_stem():
    S = load("outputs/stem/stem_synthetic_cases.csv")
    if S is None:
        return
    from gapsense.data.synthetic_stem import synth_stem
    from gapsense.masking.masks import make_mask
    from gapsense.models.baselines import linear
    from gapsense.uncertainty.ensemble import Ensemble
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    gt, meta = synth_stem(256, rng=123)
    gt = gt.astype(np.float64)
    m = make_mask(gt.shape, "random_lines", 0.6, seed=4)
    recs = {"ground truth (synthetic)": gt, "linear": linear(np.where(m, 0, gt), m)}
    for name, d, pat in (("U-Net + Fourier loss", "stem_fft", "member_0.pt"), ("U-Net, no Fourier loss", "stem_nofft", "member_0.pt")):
        p = ROOT / "outputs" / "models" / d
        if list(p.glob(pat)):
            recs[name] = Ensemble.from_dir(p, pattern=pat, use_calibration=False).predict(np.where(m, 0, gt), m)["mean"]
    for j, (k, a) in enumerate(list(recs.items())[:4]):
        show(axes[0, j], a, k)
        F = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(a - a.mean()))))
        show(axes[1, j], F[64:192, 64:192], "|FFT| (centre)", cmap="magma")
    fig.suptitle(f"SYNTHETIC STEM ({meta['lattice']}, a={meta['spacing_px']:.1f}px), 60 % random lines missing", color=INK)
    save(fig, "fig9_stem.png")


def main():
    fig_dataset()
    fig_masks()
    df = load("outputs/benchmark/all_cases.csv")
    if df is not None:
        fig_benchmark(df)
        fig_patterns(df)
        fig_calibration(df)
    fig_examples()
    fig_acquisition()
    fig_stem()


if __name__ == "__main__":
    main()
