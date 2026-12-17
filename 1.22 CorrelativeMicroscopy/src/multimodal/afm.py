"""AFM topography analysis.

Definitions (areal parameters after the stated leveling, no additional S/L filtering, following ISO 25178-2 naming):
  Sq  = sqrt(mean((z - z̄)²))         RMS height
  Sa  = mean(|z - z̄|)                arithmetic mean height
  Sz  = max(z) - min(z)              maximum height (peak-to-valley over the evaluation area)
  Ssk = mean((z - z̄)³)/Sq³           skewness
  Sku = mean((z - z̄)⁴)/Sq⁴           kurtosis
  Sdq = sqrt(mean(|∇z|²))            RMS gradient (dimensionless, µm/µm)
Original AFM values are never modified; leveling returns new arrays and records its coefficients.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import ndimage as ndi


def fit_plane(z: np.ndarray, mask: Optional[np.ndarray] = None) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares plane z ≈ a·x + b·y + c over finite (and masked) pixels. Returns (plane, coeffs)."""
    z = np.asarray(z, dtype=np.float64)
    m = np.isfinite(z) if mask is None else (np.isfinite(z) & mask)
    yy, xx = np.indices(z.shape)
    A = np.stack([xx[m], yy[m], np.ones(m.sum())], 1)
    coef, *_ = np.linalg.lstsq(A, z[m], rcond=None)
    plane = coef[0] * xx + coef[1] * yy + coef[2]
    return plane, coef


def level_plane(z: np.ndarray, mask: Optional[np.ndarray] = None) -> tuple[np.ndarray, dict]:
    plane, coef = fit_plane(z, mask)
    return np.asarray(z, float) - plane, {"operation": "least-squares plane subtraction",
                                          "coef_x_per_px": float(coef[0]), "coef_y_per_px": float(coef[1]),
                                          "offset": float(coef[2])}


def height_stats(z: np.ndarray, mask: Optional[np.ndarray] = None, px_x: float = 1.0, px_y: float = 1.0) -> dict:
    z = np.asarray(z, dtype=np.float64)
    m = np.isfinite(z) if mask is None else (np.isfinite(z) & mask)
    n = int(m.sum())
    if n < 10:
        return {"n_pixels": n, "status": "unavailable (fewer than 10 valid pixels)"}
    v = z[m]
    mu = v.mean()
    d = v - mu
    sq = float(np.sqrt((d ** 2).mean()))
    gy, gx = np.gradient(np.where(np.isfinite(z), z, mu), px_y, px_x)
    g2 = (gx ** 2 + gy ** 2)[m]
    return {
        "n_pixels": n, "min": float(v.min()), "max": float(v.max()), "mean": float(mu), "std": float(v.std()),
        "Sq": sq, "Sa": float(np.abs(d).mean()), "Sz": float(v.max() - v.min()),
        "Ssk": float((d ** 3).mean() / sq ** 3) if sq > 0 else float("nan"),
        "Sku": float((d ** 4).mean() / sq ** 4) if sq > 0 else float("nan"),
        "Sdq": float(np.sqrt(g2.mean())),
        "area_um2": float(n * abs(px_x * px_y)),
    }


def gradients(z: np.ndarray, px_x: float, px_y: float, smooth_px: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """dz/dx, dz/dy (dimensionless when z and pixel sizes share units). NaN-aware."""
    z = np.asarray(z, dtype=np.float64)
    m = np.isfinite(z)
    f = np.where(m, z, np.nanmean(z))
    if smooth_px > 0:
        f = ndi.gaussian_filter(f, smooth_px)
    gy, gx = np.gradient(f, px_y, px_x)
    bad = ~ndi.binary_erosion(m, iterations=1)
    gx[bad] = np.nan
    gy[bad] = np.nan
    return gx, gy


def profile(img: np.ndarray, p0_px: tuple[float, float], p1_px: tuple[float, float], n: Optional[int] = None,
            px_um: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear profile from p0 to p1 given as (col, row) pixels. Returns (distance_um, values)."""
    (c0, r0), (c1, r1) = p0_px, p1_px
    L = float(np.hypot(c1 - c0, r1 - r0))
    n = n or max(int(L) + 1, 2)
    cs = np.linspace(c0, c1, n)
    rs = np.linspace(r0, r1, n)
    a = np.asarray(img, dtype=np.float64)
    m = np.isfinite(a)
    vals = ndi.map_coordinates(np.where(m, a, 0.0), [rs, cs], order=1, mode="constant", cval=np.nan)
    ok = ndi.map_coordinates(m.astype(float), [rs, cs], order=1, mode="constant", cval=0.0) > 0.99
    vals[~ok] = np.nan
    return np.linspace(0, L * px_um, n), vals


def trace_retrace_repeatability(trace: np.ndarray, retrace: np.ndarray, px_x: float, max_shift_px: int = 10) -> dict:
    """Repeatability of two independent passes of the same scan lines.

    The fast-axis lateral offset (piezo hysteresis/feedback lag) is estimated by maximising the correlation of
    row-detrended profiles over integer + parabolic sub-pixel shifts; the RMS of the height difference after the
    shift is reported as a measured height-noise floor (µm).
    """
    t = np.asarray(trace, float)
    r = np.asarray(retrace, float)
    t = t - np.nanmedian(t, 1, keepdims=True)
    r = r - np.nanmedian(r, 1, keepdims=True)
    best = []
    for s in range(-max_shift_px, max_shift_px + 1):
        a = t[:, max(s, 0): t.shape[1] + min(s, 0)]
        b = r[:, max(-s, 0): r.shape[1] + min(-s, 0)]
        mm = np.isfinite(a) & np.isfinite(b)
        best.append((s, float(np.corrcoef(a[mm], b[mm])[0, 1])))
    arr = np.array(best)
    i = int(np.argmax(arr[:, 1]))
    sub = 0.0
    if 0 < i < len(arr) - 1:
        y0, y1, y2 = arr[i - 1, 1], arr[i, 1], arr[i + 1, 1]
        d = y0 - 2 * y1 + y2
        sub = 0.5 * (y0 - y2) / d if d < 0 else 0.0
    shift = arr[i, 0] + sub
    r_shift = ndi.shift(np.where(np.isfinite(r), r, 0), (0, shift), order=1, mode="nearest")
    diff = t - r_shift
    e = int(abs(shift)) + 2
    dv = diff[:, e:-e]
    dv = dv[np.isfinite(dv)]
    return {"fast_axis_shift_px": float(shift), "fast_axis_shift_um": float(shift * px_x),
            "correlation_at_shift": float(arr[i, 1]),
            "height_difference_rms_um": float(np.sqrt(np.mean((dv - dv.mean()) ** 2))),
            "height_difference_mad_um": float(1.4826 * np.median(np.abs(dv - np.median(dv)))),
            "single_pass_noise_estimate_um": float(np.sqrt(np.mean((dv - dv.mean()) ** 2)) / np.sqrt(2))}


def local_height_contrast(z: np.ndarray, region: np.ndarray, ring_px: int = 6, gap_px: int = 2) -> dict:
    """Height of a region relative to a surrounding annulus (median-based, robust)."""
    z = np.asarray(z, float)
    fin = np.isfinite(z)
    inner = region & fin
    dil1 = ndi.binary_dilation(region, iterations=gap_px)
    dil2 = ndi.binary_dilation(region, iterations=gap_px + ring_px)
    ring = dil2 & ~dil1 & fin
    if inner.sum() < 5 or ring.sum() < 5:
        return {"status": "unavailable", "n_inner": int(inner.sum()), "n_ring": int(ring.sum())}
    zi, zr = z[inner], z[ring]
    diff = float(np.median(zi) - np.median(zr))
    # bootstrap-free robust standard error of the median difference
    se = float(1.253 * np.sqrt(zi.var() / len(zi) + zr.var() / len(zr)))
    return {"status": "ok", "median_inside": float(np.median(zi)), "median_surround": float(np.median(zr)),
            "height_difference": diff, "height_difference_se": se,
            "inside_Sq": float(zi.std()), "n_inner": int(inner.sum()), "n_ring": int(ring.sum())}
