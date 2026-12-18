"""Distinct diameter populations (peaks) in an estimated distribution, for display only.

The estimate is a quantile function on a uniform grid, so its values are equally weighted draws. A Gaussian KDE in
log-diameter (CNT populations are roughly log-normal) gives a density; local maxima separated by a clear dip, and
each holding enough probability mass, are reported as populations. Never used by the agent or the score.
"""
from __future__ import annotations

import numpy as np


def find_populations(d_nm, weights=None, bw: float = 0.08, min_mass: float = 0.08, min_dip: float = 0.25, n_grid: int = 400):
    """Return (grid_nm, density_per_nm, populations). Each population is a dict with peak_nm, median_nm, lo_nm, hi_nm
    (the dips that bound it) and mass (fraction of the distribution). `min_dip` is the required relative depth of
    the dip between two neighbouring peaks: (lower peak - dip) / lower peak."""
    d = np.asarray(d_nm, float)
    w = np.ones_like(d) if weights is None else np.asarray(weights, float)
    ok = np.isfinite(d) & (d > 0) & (w > 0)
    d, w = d[ok], w[ok] / w[ok].sum()
    if len(d) < 3:
        return np.array([]), np.array([]), []
    x = np.log(d)
    g = np.linspace(x.min() - 4 * bw, x.max() + 4 * bw, n_grid)
    dens = (w[None, :] * np.exp(-0.5 * ((g[:, None] - x[None, :]) / bw) ** 2)).sum(1) / (bw * np.sqrt(2 * np.pi))
    # peaks and dips of the log-space density
    peaks = [i for i in range(1, n_grid - 1) if dens[i] >= dens[i - 1] and dens[i] > dens[i + 1]]
    # merge neighbours whose separating dip is too shallow (keep the higher peak)
    changed = True
    while changed and len(peaks) > 1:
        changed = False
        for j in range(len(peaks) - 1):
            a, b = peaks[j], peaks[j + 1]
            dip = dens[a:b + 1].min()
            low = min(dens[a], dens[b])
            if (low - dip) / low < min_dip:
                peaks.pop(j + 1 if dens[a] >= dens[b] else j)
                changed = True
                break
    # boundaries at the dips; drop populations with too little mass (merge into the neighbour)
    def bounds(pk):
        cuts = [0] + [pk[j] + int(np.argmin(dens[pk[j]:pk[j + 1] + 1])) for j in range(len(pk) - 1)] + [n_grid - 1]
        return cuts

    def masses(pk):
        cuts = bounds(pk)
        return [float(w[(x >= g[cuts[j]] if j else True) & (x < g[cuts[j + 1]] if j < len(pk) - 1 else True)].sum()) for j in range(len(pk))]

    while len(peaks) > 1:
        m = masses(peaks)
        j = int(np.argmin(m))
        if m[j] >= min_mass:
            break
        peaks.pop(j)
    cuts, m = bounds(peaks), masses(peaks)
    pops = []
    for j, pk in enumerate(peaks):
        lo_x = g[cuts[j]] if j else -np.inf
        hi_x = g[cuts[j + 1]] if j < len(peaks) - 1 else np.inf
        sel = (x >= lo_x) & (x < hi_x)
        order = np.argsort(d[sel])
        cw = np.cumsum(w[sel][order])
        med = float(d[sel][order][np.searchsorted(cw, cw[-1] / 2)]) if sel.any() else float(np.exp(g[pk]))
        pops.append({"peak_nm": float(np.exp(g[pk])), "median_nm": med,
                     "lo_nm": float(np.exp(lo_x)) if np.isfinite(lo_x) else float(d.min()),
                     "hi_nm": float(np.exp(hi_x)) if np.isfinite(hi_x) else float(d.max()), "mass": m[j]})
    grid_nm = np.exp(g)
    return grid_nm, dens / grid_nm, pops  # density per nm (change of variables from log space)
