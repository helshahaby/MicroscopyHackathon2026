"""Evaluation. Core numbers come from the OFFICIAL starter-kit ``evaluate.compute_metrics`` (unmodified),
computed on the original intensity scale and on missing pixels only. Extras:

* calibration: coverage of central Gaussian intervals at several nominal levels, mean interval
  width, miscalibration area (mean |empirical - nominal|)
* STEM: lattice spacing / orientation from the dominant Fourier peaks, Bragg-peak intensity ratio
* SPM/SICM: RMS roughness and gradient-magnitude statistics inside the gaps
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm

_KIT = Path(__file__).resolve().parents[3] / "starter_kit"
if str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))
from evaluate import compute_metrics as official_metrics  # noqa: E402

LEVELS = np.array([0.5, 0.68, 0.8, 0.9, 0.95])


def calibration_metrics(gt, mean, std, mask, levels=LEVELS):
    e = np.abs(gt - mean)[mask]
    s = np.maximum(std[mask], 1e-12)
    out = {}
    emp = []
    for lv in levels:
        z = norm.ppf(0.5 + lv / 2)
        c = float(np.mean(e <= z * s))
        emp.append(c)
        out[f"cov_{int(round(lv*100))}"] = c
    rng = float(gt.max() - gt.min()) or 1.0
    out["interval90_width_rel"] = float(2 * 1.6449 * np.mean(s) / rng)
    out["miscalibration"] = float(np.mean(np.abs(np.array(emp) - levels)))
    # Gaussian NLL in units of the data range (lower = better probabilistic fit)
    sn, en = s / rng, e / rng
    out["nll"] = float(np.mean(0.5 * np.log(2 * np.pi * sn ** 2) + 0.5 * (en / sn) ** 2))
    return out


def evaluate_case(gt, rec, mask, std=None):
    m = official_metrics(gt, rec, mask, std)
    if std is not None:
        m.update(calibration_metrics(gt, rec, std, mask))
    return m


# --------------------------------------------------------------------- STEM lattice analysis
def lattice_peaks(img, k=6, exclude_r=4):
    """Return (radius_px_freq, angle_deg) of the k strongest non-DC Fourier peaks (one half-plane)."""
    a = img - img.mean()
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    F = np.abs(np.fft.fftshift(np.fft.fft2(a * win)))
    H, W = F.shape
    cy, cx = H // 2, W // 2
    yy, xx = np.indices(F.shape)
    r = np.hypot(yy - cy, xx - cx)
    F[r < exclude_r] = 0
    F[:cy] = 0                                    # Friedel symmetry: keep one half
    from scipy.ndimage import maximum_filter
    pk = (F == maximum_filter(F, size=5)) & (F > 0)
    idx = np.argsort(F[pk])[::-1][:k]
    ys, xs = np.nonzero(pk)
    ys, xs = ys[idx], xs[idx]
    rad = np.hypot(ys - cy, xs - cx)
    ang = np.rad2deg(np.arctan2(ys - cy, xs - cx)) % 180
    return rad, ang, F[ys, xs]


def lattice_metrics(gt, rec):
    """Spacing error (%) and orientation error (deg) of the strongest Bragg peak; peak-intensity ratio."""
    rg, ag, ig = lattice_peaks(gt)
    rr, ar, ir = lattice_peaks(rec)
    if len(rg) == 0 or len(rr) == 0:
        return dict(lattice_spacing_err_pct=np.nan, lattice_angle_err_deg=np.nan, bragg_intensity_ratio=np.nan)
    H = gt.shape[0]
    # match the strongest GT peak to the closest reconstructed peak
    d = np.hypot(rr * np.cos(np.deg2rad(ar)) - rg[0] * np.cos(np.deg2rad(ag[0])),
                 rr * np.sin(np.deg2rad(ar)) - rg[0] * np.sin(np.deg2rad(ag[0])))
    j = int(np.argmin(d))
    sp_g, sp_r = H / rg[0], H / rr[j]
    dang = abs(ag[0] - ar[j]) % 180
    dang = min(dang, 180 - dang)
    return dict(lattice_spacing_err_pct=float(100 * abs(sp_r - sp_g) / sp_g), lattice_angle_err_deg=float(dang),
                bragg_intensity_ratio=float(ir[:3].sum() / ig[:3].sum()))


# --------------------------------------------------------------------- SPM texture analysis
def texture_metrics(gt, rec, mask):
    """Roughness and gradient statistics inside the gaps: ratio 1.0 = same texture as real data,
    < 1 = over-smoothed."""
    gy, gx = np.gradient(gt)
    ry, rx = np.gradient(rec)
    g, r = np.hypot(gy, gx)[mask], np.hypot(ry, rx)[mask]
    hp = lambda a: a - __import__("scipy").ndimage.gaussian_filter(a, 2)
    return dict(grad_mag_ratio=float(r.mean() / max(g.mean(), 1e-12)),
                hf_roughness_ratio=float(hp(rec)[mask].std() / max(hp(gt)[mask].std(), 1e-12)))
