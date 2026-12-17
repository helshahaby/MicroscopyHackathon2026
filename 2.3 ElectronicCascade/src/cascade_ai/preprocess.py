"""Signal preprocessing shared by data and templates.

prep(): the map is restricted to |V| <= EMAX, negatives (noise) clipped, each gate column divided by its mean (removes the
setpoint rescaling, column jitter and tip glitches, which all multiply a whole column) and smoothed along bias.
No smoothing along the gate axis: the resets are sharp in nu and carry the information.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

EMAX = 60.0
SMOOTH_MEV = 1.5
WONG_BIAS = np.linspace(-75.0, 74.6, 188)


def prep(didv, bias, emax=EMAX, smooth=SMOOTH_MEV, axis=0):
    """didv (n_bias, n_gate) -> normalised, smoothed (n_sel, n_gate). Works on the first axis (or axis=-1 for rows)."""
    didv = np.asarray(didv, float)
    if axis != 0:
        didv = np.moveaxis(didv, axis, 0)
    sel = np.abs(bias) <= emax
    M = np.clip(didv[sel], 0, None)
    M = M / (M.mean(0, keepdims=True) + 1e-12)
    M = gaussian_filter1d(M, smooth / (bias[1] - bias[0]), axis=0)
    return np.moveaxis(M, 0, axis) if axis != 0 else M


def clean(didv, k=5.0):
    """Robust despiking: replace isolated outliers (> k robust sigma from a 3x3 median) by the median; NaN -> median.
    Leaves the cascade features (smooth on the 3x3 scale) untouched."""
    D = np.asarray(didv, float).copy()
    bad = ~np.isfinite(D)
    if bad.any():
        D[bad] = np.nanmedian(D)
    med = median_filter(D, size=3, mode="nearest")
    r = D - med
    s = 1.4826 * np.median(np.abs(r)) + 1e-12
    out = np.abs(r) > k * s
    D[out] = med[out]
    return D


def column_mask(didv, bias, z=4.0):
    """Columns whose overall scale is an outlier relative to neighbours (tip glitch). Informational only: prep() already
    removes multiplicative column effects."""
    sel = np.abs(bias) <= EMAX
    m = np.log(np.clip(np.asarray(didv)[sel], 1e-6, None).mean(0))
    d = m - median_filter(m, 5, mode="nearest")
    s = 1.4826 * np.median(np.abs(d)) + 1e-9
    return np.abs(d) > z * s
