"""Figures shared by the report generator (matplotlib PNG) and the dashboard (plotly).

Colour roles (validated categorical slots, dark surface; fixed order, never cycled): one hue per strategy,
the same in every figure. Truth is drawn in the neutral text ink, never a series hue.
"""
from __future__ import annotations

import cv2
import numpy as np

SURFACE = "#191919"
TEXT = "#efefef"
TEXT2 = "#9c9c9c"
GRID = "#2e2e2e"
POLICY_COLORS = {"autopilot": "#338ced", "autopilot_stop": "#338ced", "fixed": "#e76624", "greedy": "#00a888", "random": "#d28e05",
                 "reactor_only": "#9887ef"}
LABELS = {"autopilot": "Bayesian Autopilot", "autopilot_stop": "Autopilot (adaptive stop)", "fixed": "Fixed raster", "greedy": "Greedy",
          "random": "Random", "reactor_only": "Reactor log only"}
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]


# ------------------------------------------------------------------------------------------------ images
def to_uint8(image: np.ndarray, lo: float = 0.5, hi: float = 99.5) -> np.ndarray:
    a, b = np.percentile(image, [lo, hi])
    return np.clip((image - a) / max(b - a, 1e-9) * 255, 0, 255).astype(np.uint8)


def annotate(image: np.ndarray, tubes, dx_m: float, show_labels: bool = True) -> np.ndarray:
    """RGB rendering of a frame with each measured tube's axis, outer boundaries (axis +- d/2), diameter, visible
    length and confidence. Colour encodes confidence (blue >= 0.6, yellow 0.3-0.6, red < 0.3) and every tube is
    also labelled in text, so identity never rests on colour alone."""
    g = to_uint8(image)
    rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
    n = image.shape[0]
    sc = max(1, int(round(1024 / n)))
    if sc > 1:
        rgb = cv2.resize(rgb, (n * sc, n * sc), interpolation=cv2.INTER_NEAREST)
    dx_nm = dx_m * 1e9
    for i, t in enumerate(tubes):
        col = (51, 140, 237) if t.confidence >= 0.6 else (210, 142, 5) if t.confidence >= 0.3 else (235, 98, 99)
        p0, p1 = np.asarray(t.p0) * sc, np.asarray(t.p1) * sc
        v = p1 - p0
        L = max(np.hypot(*v), 1e-9)
        nrm = np.array([-v[1], v[0]]) / L
        r = t.d_nm / 2 / dx_nm * sc
        pt = lambda p: (int(round(p[1])), int(round(p[0])))  # (row, col) -> (x, y)
        for s in (-1, 1):
            cv2.line(rgb, pt(p0 + s * r * nrm), pt(p1 + s * r * nrm), col, 1, cv2.LINE_AA)
        cv2.line(rgb, pt(p0), pt(p1), col, 1, cv2.LINE_AA)
        if show_labels:
            mid = 0.5 * (p0 + p1) + (r + 8) * nrm
            label = f"#{i} {t.d_nm:.2f} nm | {t.length_nm:.0f} nm | c={t.confidence:.2f}"
            if t.flags:
                label += " | " + ",".join(t.flags)
            x, y = pt(mid)
            x, y = int(np.clip(x, 2, rgb.shape[1] - 330)), int(np.clip(y, 14, rgb.shape[0] - 4))
            cv2.putText(rgb, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(rgb, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (239, 239, 239), 1, cv2.LINE_AA)
    # scale bar
    bar_nm = 10 ** np.floor(np.log10(n * dx_nm / 4))
    bl = int(bar_nm / dx_nm * sc)
    h = rgb.shape[0]
    cv2.rectangle(rgb, (16, h - 24), (16 + bl, h - 18), (239, 239, 239), -1)
    cv2.putText(rgb, f"{bar_nm:g} nm", (16, h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (239, 239, 239), 1, cv2.LINE_AA)
    return rgb


# ------------------------------------------------------------------------------------------------ matplotlib
def mpl_style():
    import matplotlib.pyplot as plt

    plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "text.color": TEXT,
                         "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.edgecolor": GRID, "grid.color": GRID,
                         "axes.grid": True, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                         "legend.frameon": False, "lines.linewidth": 2.0})
    return plt


def learning_curve_png(mc: dict, grid: np.ndarray, xlabel: str, path, title: str, order=("autopilot", "fixed", "greedy", "random")):
    plt = mpl_style()
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for pol in order:
        if pol not in mc:
            continue
        m, se = mc[pol]
        ax.plot(grid, m, color=POLICY_COLORS[pol], label=LABELS[pol])
        ax.fill_between(grid, m - se, m + se, color=POLICY_COLORS[pol], alpha=0.15, linewidth=0)
        ax.annotate(LABELS[pol], (grid[-1], m[-1]), xytext=(4, 0), textcoords="offset points", color=TEXT2, fontsize=8, va="center")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("mean official W1 (nm)")
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def per_sample_png(df, path, policies=("autopilot_stop", "fixed", "greedy", "random", "reactor_only")):
    plt = mpl_style()
    piv = df[df.policy.isin(policies)].groupby(["sid", "policy"]).w1.mean().unstack()
    piv = piv.loc[sorted(piv.index, key=lambda s: int(s[1:]))]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    k = len([p for p in policies if p in piv])
    wbar = 0.8 / k
    x = np.arange(len(piv))
    for i, pol in enumerate([p for p in policies if p in piv]):
        ax.bar(x + (i - (k - 1) / 2) * wbar, piv[pol].to_numpy(), wbar * 0.9, color=POLICY_COLORS[pol], label=LABELS[pol])
    ax.set_xticks(x, piv.index, fontsize=8)
    ax.set_ylabel("official W1 (nm)")
    ax.set_title("Per-sample W1 on held-out syntheses (lower is better)", color=TEXT, fontsize=11, loc="left")
    ax.legend(ncol=5, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def distribution_png(est_q: np.ndarray, Q: np.ndarray, measured: np.ndarray, path, truth_q: np.ndarray | None = None, prior_q=None, title=""):
    plt = mpl_style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    if len(measured):
        a.hist(measured, bins=min(30, max(8, len(measured) // 2)), color=POLICY_COLORS["autopilot"], alpha=0.85, edgecolor=SURFACE, linewidth=1)
    a.set_xlabel("measured outer diameter (nm)")
    a.set_ylabel("tubes")
    a.set_title(f"Measured tubes (n={len(measured)})", color=TEXT, fontsize=10, loc="left")
    if prior_q is not None:
        b.plot(Q, prior_q, color=POLICY_COLORS["reactor_only"], label="reactor prior")
    b.plot(Q, est_q, color=POLICY_COLORS["autopilot"], label="autopilot estimate")
    if truth_q is not None:
        b.plot(Q, truth_q, color=TEXT, linestyle="--", linewidth=1.5, label="truth (offline)")
    b.set_xlabel("quantile")
    b.set_ylabel("outer diameter (nm)")
    b.set_title(title or "Quantile function", color=TEXT, fontsize=10, loc="left")
    b.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ plotly
def plotly_layout(fig, title: str = "", height: int = 360, xtitle: str = "", ytitle: str = ""):
    fig.update_layout(template="plotly_dark", paper_bgcolor=SURFACE, plot_bgcolor=SURFACE, height=height, margin=dict(l=50, r=20, t=40, b=45),
                      title=dict(text=title, x=0.01, font=dict(size=14, color=TEXT)), font=dict(color=TEXT2, size=12),
                      legend=dict(orientation="h", y=-0.22, x=0, font=dict(color=TEXT2)), hovermode="x unified")
    fig.update_xaxes(title=xtitle, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(title=ytitle, gridcolor=GRID, zeroline=False)
    return fig
