"""Static report figures (PNG) generated *only* from saved analysis outputs (arrays.npz + JSON).

Colour rules: images use grayscale or a single-hue sequential map; signed differences use a two-hue diverging map
with a neutral grey midpoint; categorical series use validated reference slots 1–4 in fixed order.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from skimage.segmentation import find_boundaries

SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600"]   # reference categorical slots 1–4 (light)
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#8fb8ea", "#d9d9d9", "#f5a77d", "#b84a12"])
SEQ = LinearSegmentedColormap.from_list("seq", ["#f3f7fd", "#9cc4f2", "#257de0", "#0f3f7a"])

plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "text.color": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlesize": 9.5, "axes.titleweight": "bold",
                     "figure.dpi": 110, "savefig.bbox": "tight", "axes.grid": False})


def _load(out: Path):
    A = np.load(out / "arrays.npz")
    J = lambda n: json.load(open(out / n, encoding="utf-8")) if (out / n).exists() else None
    return A, J


def _extent(A, field):
    g = A[f"{field}__geometry"]
    return [g[0], g[1], g[3], g[2]]


def _show(ax, img, title, cmap="gray", extent=None, sym=False, cbar=None, pct=(1, 99)):
    v = np.asarray(img, float)
    fin = np.isfinite(v)
    if not fin.any():
        ax.set_title(title + " (no data)")
        ax.axis("off")
        return None
    lo, hi = np.percentile(v[fin], pct)
    if sym:
        m = max(abs(lo), abs(hi))
        lo, hi = -m, m
    im = ax.imshow(np.ma.masked_invalid(v), cmap=cmap, vmin=lo, vmax=hi, extent=extent, interpolation="nearest")
    ax.set_title(title, loc="left")
    ax.tick_params(labelsize=7)
    if cbar:
        c = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        c.set_label(cbar, fontsize=7)
        c.ax.tick_params(labelsize=6)
    return im


def fig_overview(out: Path, A, J, field: str, keys: list[str], name: str):
    keys = [k for k in keys if f"{field}__layer__{k}" in A]
    if not keys:
        return
    n = len(keys)
    cols = min(4, n)
    rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(3.3 * cols, 3.2 * rows), squeeze=False)
    ext = _extent(A, field)
    for ax, k in zip(axs.flat, keys):
        cm = SEQ if k.startswith(("afm", "bsd_height", "fire", "eds")) else "gray"
        _show(ax, A[f"{field}__layer__{k}"], k, cm, ext)
        ax.set_xlabel("x (µm, stage)", fontsize=7)
    for ax in list(axs.flat)[n:]:
        ax.axis("off")
    fig.suptitle(f"{name} — registered channels on the {field} reference grid", x=0.01, ha="left", fontsize=11)
    fig.savefig(out / "figures" / f"overview_{field}.png")
    plt.close(fig)


def fig_features(out: Path, A, J, field: str, base_key: str, recs: list[dict], name: str):
    bk = f"{field}__layer__{base_key}"
    if bk not in A:
        return
    fig, ax = plt.subplots(figsize=(7.5, 7.2))
    ext = _extent(A, field)
    _show(ax, A[bk], f"{name} — detected features ({field}); top recommendations numbered", "gray", ext)
    H, W = A[bk].shape
    lab_keys = [k for k in A.files if k.startswith(f"{field}__labels__")]
    for i, k in enumerate(lab_keys):
        b = find_boundaries(A[k], mode="outer")
        rgba = np.zeros((H, W, 4))
        col = matplotlib.colors.to_rgb(SLOT[i % 4])
        rgba[b] = (*col, 0.9)
        ax.imshow(rgba, extent=ext, interpolation="nearest")
        ax.plot([], [], color=SLOT[i % 4], lw=2, label=k.split("__")[-1])
    top = [r for r in recs if r["field"] == field][:10]
    for r in top:
        ax.annotate(str(r["rank"]), (r["x_um"], r["y_um"]), color=TEXT, fontsize=8, fontweight="bold",
                    ha="center", va="center", bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec=TEXT, lw=0.8))
    ax.legend(loc="lower left", fontsize=7, frameon=True, framealpha=0.9)
    ax.set_xlabel("x (µm, stage)")
    ax.set_ylabel("y (µm, stage)")
    fig.savefig(out / "figures" / f"features_{field}.png")
    plt.close(fig)


def fig_demo1(out: Path, A, J, field: str, name: str):
    d = J(f"demo1_bsd_vs_afm_{field}.json")
    pre = f"{field}__demo1__"
    if d is None or f"{pre}afm_height" not in A:
        return
    r0, r1, c0, c1 = A[f"{pre}rect"]
    g = A[f"{field}__geometry"]
    px = (g[1] - g[0]) / (A[f"{field}__layer__se"].shape[1] - 1)
    ext = [g[0] + c0 * px, g[0] + c1 * px, g[2] + r1 * px, g[2] + r0 * px]
    # panel 1: quadrants + directional contrasts
    fig, axs = plt.subplots(2, 4, figsize=(16, 7.4))
    fig.subplots_adjust(wspace=0.5, hspace=0.3)
    for ax, q in zip(axs[0], ("NE", "NW", "SE", "SW")):
        _show(ax, A[f"{field}__layer__bsd_{q}"][r0:r1 + 1, c0:c1 + 1], f"BSD {q} (raw)", "gray", ext)
    _show(axs[1, 0], A[f"{pre}S"], "BSD sum (gain-normalised)", "gray", ext)
    _show(axs[1, 1], A[f"{pre}D_NE_SW"], "(NE−SW)/(NE+SW)", DIVERGING, ext, sym=True, cbar="dimensionless")
    _show(axs[1, 2], A[f"{pre}D_NW_SE"], "(NW−SE)/(NW+SE)", DIVERGING, ext, sym=True, cbar="dimensionless")
    _show(axs[1, 3], A[f"{pre}D_saddle"], "(NE+SW−NW−SE)/ΣQ", DIVERGING, ext, sym=True, cbar="dimensionless")
    fig.suptitle(f"{name} — Demo 1: four-quadrant BSD signals over the AFM overlap", x=0.01, ha="left", fontsize=11)
    fig.savefig(out / "figures" / f"demo1_quadrants_{field}.png")
    plt.close(fig)
    # panel 2: slopes and heights
    fig, axs = plt.subplots(2, 4, figsize=(16, 7.4))
    fig.subplots_adjust(wspace=0.5, hspace=0.3)
    _show(axs[0, 0], A[f"{pre}afm_gx"], "AFM ∂z/∂x", DIVERGING, ext, sym=True, cbar="µm/µm")
    _show(axs[0, 1], A[f"{pre}bsd_pred_gx"], "BSD-predicted ∂z/∂x (out-of-fold)", DIVERGING, ext, sym=True, cbar="µm/µm")
    _show(axs[0, 2], A[f"{pre}afm_gy"], "AFM ∂z/∂y", DIVERGING, ext, sym=True, cbar="µm/µm")
    _show(axs[0, 3], A[f"{pre}bsd_pred_gy"], "BSD-predicted ∂z/∂y (out-of-fold)", DIVERGING, ext, sym=True, cbar="µm/µm")
    _show(axs[1, 0], A[f"{pre}afm_height_levelled"], "AFM height (plane removed)", SEQ, ext, cbar="µm")
    _show(axs[1, 1], A[f"{pre}bsd_height_levelled"], "BSD-derived height (relative)", SEQ, ext, cbar="µm")
    if f"{pre}vendor_sfs_levelled" in A:
        _show(axs[1, 2], A[f"{pre}vendor_sfs_levelled"], "Vendor SfS height (plane removed)", SEQ, ext, cbar="µm (as stored)")
    cls = A[f"{pre}agreement_class"].astype(float)
    cls[cls == 0] = np.nan
    cm = ListedColormap(["#d9d9d9", SLOT[1], SLOT[3], SLOT[0]])
    axs[1, 3].imshow(np.ma.masked_invalid(cls), cmap=cm, vmin=0.5, vmax=4.5, extent=ext, interpolation="nearest")
    axs[1, 3].set_title("Local agreement (1-µm window)", loc="left")
    for lab, col in zip(("not testable", "disagree r<0.3", "weak 0.3–0.6", "agree r≥0.6"), ["#d9d9d9", SLOT[1], SLOT[3], SLOT[0]]):
        axs[1, 3].plot([], [], "s", color=col, label=lab)
    axs[1, 3].legend(fontsize=6, loc="lower left", framealpha=0.9)
    fig.suptitle(f"{name} — Demo 1: BSD-derived geometry vs independent AFM", x=0.01, ha="left", fontsize=11)
    fig.savefig(out / "figures" / f"demo1_geometry_{field}.png")
    plt.close(fig)
    # panel 3: scatter (hexbin density) + profile
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    fig.subplots_adjust(wspace=0.3)
    a = A[f"{pre}afm_height_levelled"].ravel() * 1000
    b = A[f"{pre}bsd_height_levelled"].ravel() * 1000
    m = np.isfinite(a) & np.isfinite(b)
    axs[0].hexbin(b[m], a[m], gridsize=70, cmap=SEQ, bins="log", mincnt=1)
    hv = d["height_validation"]["all_valid"]
    lr = d["height_validation"].get("local_relief_highpass_3um_excluding_mask", {})
    axs[0].set_xlabel("BSD-derived height (nm, relative)")
    axs[0].set_ylabel("AFM height (nm, plane removed)")
    axs[0].set_title(f"BSD-derived vs AFM height\nall pixels r {hv['pearson']:.2f}, RMSE {1000 * hv['rmse']:.0f} nm; "
                     f"matrix local relief r {lr.get('pearson', float('nan')):.2f}", loc="left")
    if f"{pre}vendor_sfs_levelled" in A:
        v = A[f"{pre}vendor_sfs_levelled"].ravel() * 1000
        mv = np.isfinite(a) & np.isfinite(v)
        axs[1].hexbin(v[mv], a[mv], gridsize=70, cmap=SEQ, bins="log", mincnt=1)
        vv = d["vendor_sfs_validation"]["absolute_um"]
        lim = np.nanpercentile(np.abs(np.r_[a[mv], v[mv]]), 99.5)
        axs[1].plot([-lim, lim], [-lim, lim], color=TEXT2, lw=1, ls="--")
        axs[1].text(lim * 0.95, lim * 0.85, "1:1", color=TEXT2, fontsize=7, ha="right")
        axs[1].set_xlabel("Vendor SfS height (nm, as stored)")
        axs[1].set_ylabel("AFM height (nm)")
        axs[1].set_title(f"Vendor SfS vs AFM height\nPearson {vv['pearson']:.2f}, OLS slope AFM/SfS {vv['ols_slope_truth_on_pred']:.2f}", loc="left")
    # profile through the row with the largest AFM relief
    z = A[f"{pre}afm_height_levelled"]
    row = int(np.nanargmax(np.nanstd(z, axis=1)))
    x = np.arange(z.shape[1]) * px
    axs[2].plot(x, 1000 * z[row], color=SLOT[0], lw=2, label="AFM")
    axs[2].plot(x, 1000 * A[f"{pre}bsd_height_levelled"][row], color=SLOT[1], lw=2, label="BSD-derived")
    if f"{pre}vendor_sfs_levelled" in A:
        axs[2].plot(x, 1000 * A[f"{pre}vendor_sfs_levelled"][row], color=SLOT[2], lw=2, label="Vendor SfS")
    axs[2].set_xlabel("distance along profile (µm)")
    axs[2].set_ylabel("height (nm)")
    axs[2].set_title(f"Line profile\n(row {row + r0} of reference grid, largest relief)", loc="left")
    axs[2].legend(fontsize=7, frameon=False)
    axs[2].grid(color=GRID, lw=0.6)
    for ax in axs[:2]:
        ax.grid(color=GRID, lw=0.6)
    fig.savefig(out / "figures" / f"demo1_comparison_{field}.png")
    plt.close(fig)


def fig_recommendations(out: Path, recs: list[dict], name: str):
    top = recs[:12][::-1]
    if not top:
        return
    groups = {"information gain": ["expected_information_gain"],
              "conflict & uncertainty": ["evidence_conflict", "detection_uncertainty", "registration_uncertainty"],
              "scientific signal": ["scientific_relevance", "compositional_heterogeneity", "topographic_anomaly", "boundary_complexity"]}
    from ..recommendations.engine import WEIGHTS
    norm = sum(w for k, w in WEIGHTS.items() if k != "cost_penalty")
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(top) + 1.2))
    y = np.arange(len(top))
    left = np.zeros(len(top))
    for (g, keys), col in zip(groups.items(), SLOT):
        val = np.array([sum(r["score_breakdown"].get(k, 0) for k in keys) / norm for r in top])
        ax.barh(y, val, left=left, color=col, height=0.62, edgecolor="white", linewidth=2, label=g)
        left += val
    for yi, r in zip(y, top):
        ax.text(left[yi] + 0.01, yi, f"{r['priority_score']:.2f} · {r['recommended_action'][:48]}", va="center", fontsize=7, color=TEXT)
    ax.set_yticks(y, [f"#{r['rank']} {r['feature_id']}" for r in top], fontsize=7.5)
    ax.set_xlim(0, 1.6)
    ax.set_xlabel("priority score (heuristic, 0–1) — stacked by component group")
    ax.legend(fontsize=7, loc="lower right", frameon=False)
    ax.set_title(f"{name} — ranked candidates for the next measurement", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.savefig(out / "figures" / "recommendations.png")
    plt.close(fig)


def fig_retro(out: Path, J, name: str):
    R = J("retrospective_validation.json") or {}
    for field, d in R.items():
        rows = d.get("rows", [])
        if len(rows) < 3:
            continue
        p = [r["predicted_eig_afm_bits"] for r in rows]
        q = [r["realized_entropy_reduction_T_bits"] for r in rows]
        fig, ax = plt.subplots(figsize=(5.2, 4.2))
        ax.scatter(p, q, s=28, color=SLOT[0], edgecolor="white", linewidth=1)
        ax.axhline(0, color=TEXT2, lw=0.8)
        ax.set_xlabel("predicted EIG of an AFM scan (bits, AFM hidden)")
        ax.set_ylabel("realised entropy reduction on T (bits)")
        sp = d.get("spearman_predicted_vs_realized")
        ax.set_title(f"Retrospective check ({field}): Spearman {'n/a' if sp is None else f'{sp:.2f}'}, n={len(rows)}", loc="left")
        ax.grid(color=GRID, lw=0.6)
        ax.text(0.01, -0.16, "RETROSPECTIVE: uses AFM data already in the dataset, not a new acquisition.",
                transform=ax.transAxes, fontsize=6.5, color=TEXT2)
        fig.savefig(out / "figures" / f"retrospective_{field}.png")
        plt.close(fig)


OVERVIEW_KEYS = {
    "brass": {"main": ["se", "bsd_sum", "bsd_composition", "bsd_sfs_height", "afm_trace", "eds_Cu_fraction_L",
                       "eds_CuZn_Ka_sum", "bsd_height_estimate"]},
    "polymer": {"fine": ["se", "bsd_composition", "bsd_sfs_height", "afm_trace", "fire_stiffness", "fire_adhesion",
                         "bsd_height_estimate", "eds_total_counts"],
                "broad": ["se", "bsd_composition", "bsd_sfs_height", "afm_trace", "fire_stiffness", "fire_adhesion"]},
    "superconducting_wire": {"field60": ["se", "eds_Nb", "eds_Cu", "eds_Sn", "eds_Ta", "afm_topography", "afm_phase"],
                             "overview700": ["se", "eds_Cu", "eds_Nb", "eds_Sn", "eds_Si", "eds_O", "eds_Al"]},
}


def make_all(material: str, out: Path):
    out = Path(out)
    (out / "figures").mkdir(exist_ok=True)
    A, J = _load(out)
    S = J("summary.json")
    recs = J("recommendations.json") or []
    name = S["display_name"]
    for field in S["fields"]:
        fig_overview(out, A, J, field, OVERVIEW_KEYS.get(material, {}).get(field, ["se"]), name)
        fig_features(out, A, J, field, "se", recs, name)
        fig_demo1(out, A, J, field, name)
    fig_recommendations(out, recs, name)
    fig_retro(out, J, name)
