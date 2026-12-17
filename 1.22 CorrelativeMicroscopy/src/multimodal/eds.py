"""EDS spectrum-image analysis.

* Energy-calibration verification against tabulated X-ray line energies.
* Net line intensities by peak-window integration with linear background interpolated from side windows.
  Window width follows the detector resolution model FWHM(E)² = FWHM₀² + 2.355²·F·ε·E (F = 0.12 Fano factor,
  ε = 3.85 eV per electron-hole pair in Si) with FWHM₀ chosen so that FWHM(Mn Kα, 5895 eV) = 130 eV
  (a typical SDD value; the actual detector resolution is not recorded in the metadata → assumption, documented).
* Poisson uncertainty propagation for every derived quantity.

The reported Cu fraction ``N_Cu/(N_Cu+N_Zn)`` is a **net K-line intensity fraction**, not an atomic or weight fraction:
no standards, k-factors or ZAF matrix corrections are available.  It is used as a relative compositional index.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

# Tabulated line energies (eV), Bearden / NIST X-ray transition database values
LINES = {
    "C_Ka": 277, "N_Ka": 392, "O_Ka": 525, "Cu_La": 930, "Zn_La": 1012, "Al_Ka": 1487, "Ta_Ma": 1710,
    "Si_Ka": 1740, "Nb_La": 2166, "Sn_La": 3444, "Ti_Ka": 4511, "Cu_Ka": 8048, "Zn_Ka": 8639, "Cu_Kb": 8905,
    "Zn_Kb": 9572,
}

FANO, EPS_EV, FWHM_MN = 0.12, 3.85, 130.0
_FWHM0_SQ = FWHM_MN ** 2 - 2.355 ** 2 * FANO * EPS_EV * 5895.0


def fwhm_eV(E: float) -> float:
    return float(np.sqrt(max(_FWHM0_SQ + 2.355 ** 2 * FANO * EPS_EV * E, 1.0)))


@dataclass
class LineWindow:
    line: str
    center: float
    lo: float
    hi: float
    bg_left: tuple[float, float]
    bg_right: tuple[float, float]


def line_window(line: str, k_fwhm: float = 1.2, bg_gap: float = 0.3, bg_width: float = 0.8,
                center_override: Optional[float] = None) -> LineWindow:
    E = center_override if center_override is not None else LINES[line]
    w = fwhm_eV(E)
    # peak window E ± k·FWHM (k = 1.2 → ±2.8σ, captures > 99 % of a Gaussian line)
    lo, hi = E - k_fwhm * w, E + k_fwhm * w
    gap, bw = bg_gap * w, bg_width * w
    return LineWindow(line, E, lo, hi, (lo - gap - bw, lo - gap), (hi + gap, hi + gap + bw))


def _sum_window(spec: np.ndarray, e: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, int]:
    m = (e >= lo) & (e < hi)
    return spec[..., m].sum(-1), int(m.sum())


def net_intensity(spec: np.ndarray, e: np.ndarray, win: LineWindow) -> tuple[np.ndarray, np.ndarray]:
    """Net counts and 1σ Poisson uncertainty for a peak window (works for single spectra or cubes)."""
    spec = np.asarray(spec, dtype=np.float64)
    G, ng = _sum_window(spec, e, win.lo, win.hi)
    L, nl = _sum_window(spec, e, *win.bg_left)
    R, nr = _sum_window(spec, e, *win.bg_right)
    if ng == 0 or nl == 0 or nr == 0:
        nan = np.full(np.shape(G), np.nan)
        return nan, nan
    # linear background: per-channel mean of the side windows, scaled to the peak window width
    bg = 0.5 * (L / nl + R / nr) * ng
    var_bg = (0.5 * ng) ** 2 * (L / nl ** 2 + R / nr ** 2)
    net = G - bg
    sigma = np.sqrt(np.maximum(G + var_bg, 1.0))
    return net, sigma


def verify_calibration(spectrum: np.ndarray, e: np.ndarray, lines: list[str], search_eV: Optional[float] = None) -> list[dict]:
    """Locate each line's peak by a 3-point parabolic fit around the maximum within ±search window
    (default ±max(0.6·FWHM, 3 bins) so that neighbouring lines, e.g. Cu Lα/Zn Lα, are not confused)."""
    out = []
    de = float(np.median(np.diff(e)))
    for ln in lines:
        E0 = LINES[ln]
        sw = search_eV if search_eV is not None else max(0.6 * fwhm_eV(E0), 3 * de)
        m = np.where((e >= E0 - sw) & (e <= E0 + sw))[0]
        if len(m) < 3:
            out.append({"line": ln, "tabulated_eV": E0, "measured_eV": None, "status": "outside range"})
            continue
        from scipy.ndimage import gaussian_filter1d
        sm = gaussian_filter1d(np.asarray(spectrum, float), 1.0)
        i = m[np.argmax(sm[m])]
        # background-subtracted centroid over ±0.6·FWHM around the (smoothed) maximum
        # local fit: Gaussian (free centre/amplitude/width) + linear background over ±1·FWHM
        from scipy.optimize import curve_fit
        fw = fwhm_eV(E0)
        sel = np.where(np.abs(e - e[i]) <= fw)[0]
        xx = np.asarray(e[sel], float)
        yy = np.asarray(spectrum[sel], float)
        g = lambda x, A, mu, sg, b0, b1: A * np.exp(-0.5 * ((x - mu) / sg) ** 2) + b0 + b1 * (x - e[i])
        try:
            p0 = [max(yy.max() - yy.min(), 1), e[i], fw / 2.355, yy.min(), 0.0]
            popt, _ = curve_fit(g, xx, yy, p0=p0, sigma=np.sqrt(np.maximum(yy, 1)), maxfev=4000)
            off = (popt[1] - e[i]) / de if abs(popt[1] - e[i]) < fw else 0.0
        except Exception:
            off = 0.0
        Em = float(e[i] + off * de)
        snr = float(spectrum[i] / np.sqrt(max(np.median(spectrum[m]), 1)))
        out.append({"line": ln, "tabulated_eV": E0, "measured_eV": Em, "deviation_eV": Em - E0,
                    "bin_width_eV": de, "peak_snr": snr,
                    "status": "ok" if abs(Em - E0) <= 2 * de and snr > 5 else "not_detected_or_shifted"})
    return out


def calibration_correction(checks: list[dict], min_snr: float = 20.0) -> dict:
    """Linear correction E_true = gain·E_stored + offset from lines detected with high SNR (least squares).

    With a single usable line only an offset is estimated.  Returned dict is stored with every result."""
    pts = [(c["measured_eV"], c["tabulated_eV"]) for c in checks
           if c.get("measured_eV") is not None and c.get("status") == "ok" and c.get("peak_snr", 0) >= min_snr]
    if not pts:
        return {"gain": 1.0, "offset_eV": 0.0, "n_lines": 0, "residual_rms_eV": None}
    P = np.array(pts)
    if len(P) >= 3 and np.ptp(P[:, 0]) > 1000:
        A = np.stack([P[:, 0], np.ones(len(P))], 1)
        (g, o), *_ = np.linalg.lstsq(A, P[:, 1], rcond=None)
    else:
        g, o = 1.0, float(np.mean(P[:, 1] - P[:, 0]))
    res = P[:, 1] - (g * P[:, 0] + o)
    return {"gain": float(g), "offset_eV": float(o), "n_lines": len(P),
            "residual_rms_eV": float(np.sqrt(np.mean(res ** 2)))}


def fraction_with_error(a: np.ndarray, sa: np.ndarray, b: np.ndarray, sb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """f = a/(a+b) and its propagated 1σ uncertainty (independent Poisson errors)."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    s = a + b
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where(s > 0, a / s, np.nan)
        sf = np.where(s > 0, np.sqrt((b * sa) ** 2 + (a * sb) ** 2) / s ** 2, np.nan)
    return f, sf


def cube_line_maps(counts: np.ndarray, e: np.ndarray, lines: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    c = np.asarray(counts, dtype=np.float64)
    return {ln: net_intensity(c, e, line_window(ln)) for ln in lines}


def roi_spectrum(counts: np.ndarray, mask: np.ndarray) -> np.ndarray:
    c = np.asarray(counts)
    return c[mask].sum(0).astype(np.float64)


# ----------------------------------------------------------------------------- linear peak fitting (overlaps)
def _fwhm_with(E: float, fwhm_mn: float) -> float:
    f0 = fwhm_mn ** 2 - 2.355 ** 2 * FANO * EPS_EV * 5895.0
    return float(np.sqrt(max(f0 + 2.355 ** 2 * FANO * EPS_EV * E, 1.0)))


def design_matrix(e: np.ndarray, lines: list[str], region: tuple[float, float], fwhm_mn: float,
                  bg_order: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Columns: unit-area Gaussians (one per line, fixed centre/width) + polynomial background."""
    m = (e >= region[0]) & (e <= region[1])
    ee = e[m]
    de = float(np.median(np.diff(e)))
    cols = []
    for ln in lines:
        s = _fwhm_with(LINES[ln], fwhm_mn) / 2.3548
        g = np.exp(-0.5 * ((ee - LINES[ln]) / s) ** 2) / (s * np.sqrt(2 * np.pi)) * de
        cols.append(g)
    x = (ee - ee.mean()) / (np.ptp(ee) / 2 + 1e-9)
    for p in range(bg_order + 1):
        cols.append(x ** p)
    return np.stack(cols, 1), m


def fit_resolution(spectrum: np.ndarray, e: np.ndarray, lines: list[str], region: tuple[float, float],
                   grid=np.arange(100.0, 200.1, 2.0)) -> tuple[float, list]:
    """Detector resolution (FWHM at Mn Kα) minimising the Poisson-weighted χ² of the linear fit."""
    y = np.asarray(spectrum, float)
    res = []
    for fw in grid:
        A, m = design_matrix(e, lines, region, fw)
        w = 1 / np.sqrt(np.maximum(y[m], 1))
        th, *_ = np.linalg.lstsq(A * w[:, None], y[m] * w, rcond=None)
        chi2 = float(((((A @ th) - y[m]) * w) ** 2).sum()) / max(int(m.sum()) - A.shape[1], 1)
        res.append((float(fw), chi2))
    best = min(res, key=lambda t: t[1])[0]
    return best, res


def fit_lines(counts: np.ndarray, e: np.ndarray, lines: list[str], region: tuple[float, float],
              fwhm_mn: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per-pixel linear LSQ peak areas (counts) with Poisson 1σ: Var(θ) = (P∘P)·y, P = pinv(A)."""
    A, m = design_matrix(e, lines, region, fwhm_mn)
    P = np.linalg.pinv(A)                         # (k, n)
    c = np.asarray(counts, dtype=np.float64)[..., m]
    theta = c @ P.T
    var = np.maximum(c, 0) @ (P ** 2).T
    return {ln: (theta[..., i], np.sqrt(np.maximum(var[..., i], 1e-12))) for i, ln in enumerate(lines)}


K_GROUP = (["Cu_Ka", "Cu_Kb", "Zn_Ka", "Zn_Kb"], (7600.0, 9900.0))
L_GROUP = (["Cu_La", "Zn_La"], (780.0, 1180.0))


def brass_composition_maps(counts: np.ndarray, e: np.ndarray, fwhm_mn: Optional[float] = None) -> dict:
    """Cu/Zn K- and L-line areas (linear peak fit), Cu intensity fractions with Poisson σ, total counts."""
    total = np.asarray(counts, dtype=np.float64).sum(-1)
    sumspec = np.asarray(counts, dtype=np.float64).sum((0, 1))
    checks = verify_calibration(sumspec, e, ["Cu_La", "Zn_La", "Cu_Ka", "Zn_Ka", "Cu_Kb", "Zn_Kb"])
    cal = calibration_correction(checks)
    e = cal["gain"] * np.asarray(e, float) + cal["offset_eV"]
    if fwhm_mn is None:
        fwhm_mn, _ = fit_resolution(sumspec, e, *K_GROUP)
    K = fit_lines(counts, e, *K_GROUP, fwhm_mn)
    L = fit_lines(counts, e, *L_GROUP, fwhm_mn)
    fK, sK = fraction_with_error(*K["Cu_Ka"], *K["Zn_Ka"])
    fL, sL = fraction_with_error(*L["Cu_La"], *L["Zn_La"])
    return {
        "Cu_Ka": K["Cu_Ka"][0], "Cu_Ka_sigma": K["Cu_Ka"][1], "Zn_Ka": K["Zn_Ka"][0], "Zn_Ka_sigma": K["Zn_Ka"][1],
        "Cu_La": L["Cu_La"][0], "Zn_La": L["Zn_La"][0],
        "Cu_fraction_K": fK, "Cu_fraction_K_sigma": sK, "Cu_fraction_L": fL, "Cu_fraction_L_sigma": sL,
        "total_counts": total, "fitted_resolution_fwhm_MnKa_eV": fwhm_mn,
        "calibration_checks": checks, "energy_correction": cal,
    }


# ----------------------------------------------------------------------------- ROI spectra (feature vs surround)
SCREEN_LINES = {"C_Ka": 277, "N_Ka": 392, "O_Ka": 525, "Na_Ka": 1041, "Mg_Ka": 1254, "Al_Ka": 1487, "Si_Ka": 1740,
                "P_Ka": 2013, "S_Ka": 2307, "Pb_Ma": 2346, "Cl_Ka": 2622, "Sn_La": 3444, "Ca_Ka": 3692, "Cr_Ka": 5415,
                "Mn_Ka": 5899, "Fe_Ka": 6404, "Ni_Ka": 7478, "Pb_La": 10551}


def roi_element_screen(counts: np.ndarray, e: np.ndarray, inside: np.ndarray, ring: np.ndarray,
                       energy_correction: Optional[dict] = None, z_thr: float = 5.0) -> dict:
    """Compare the summed spectrum inside a region with its surround, per screened line.

    For each line: net intensity (window, linear background) per 10⁶ total counts inside vs surround, the difference
    and its Poisson z-score.  Lines overlapping major Cu/Zn lines (Na Kα vs Zn Lα) are flagged.  Detection of an excess
    is an *indication* of an element, not an identification (no overlap deconvolution beyond this screen).
    """
    c = np.asarray(counts)
    ee = np.asarray(e, float)
    if energy_correction:
        ee = energy_correction["gain"] * ee + energy_correction["offset_eV"]
    si = c[inside].sum(0).astype(float)
    sr = c[ring].sum(0).astype(float)
    Ti, Tr = si.sum(), sr.sum()
    out = {"n_pixels_inside": int(inside.sum()), "n_pixels_surround": int(ring.sum()),
           "total_counts_inside": float(Ti), "total_counts_surround": float(Tr),
           "counts_per_pixel_inside": float(Ti / max(inside.sum(), 1)),
           "counts_per_pixel_surround": float(Tr / max(ring.sum(), 1)), "lines": {}}
    if Ti < 1000 or Tr < 1000:
        out["status"] = "insufficient counts"
        return out
    for ln, E in SCREEN_LINES.items():
        win = line_window(ln, center_override=E) if ln in LINES else line_window("Cu_Ka", center_override=E)
        ni, si_ = net_intensity(si, ee, win)
        nr, sr_ = net_intensity(sr, ee, win)
        a, sa = ni / Ti * 1e6, si_ / Ti * 1e6
        b, sb = nr / Tr * 1e6, sr_ / Tr * 1e6
        z = (a - b) / np.sqrt(sa ** 2 + sb ** 2)
        out["lines"][ln] = {"energy_eV": E, "inside_per_1e6": float(a), "surround_per_1e6": float(b),
                            "difference_per_1e6": float(a - b), "z": float(z),
                            "overlap_warning": ("Zn Lα (1012 eV)" if ln == "Na_Ka" else
                                                "S Kα / Pb Mα overlap (2307/2346 eV)" if ln in ("S_Ka", "Pb_Ma") else None)}
    out["significant_excess"] = sorted([k for k, v in out["lines"].items() if v["z"] >= z_thr], key=lambda k: -out["lines"][k]["z"])
    out["significant_deficit"] = sorted([k for k, v in out["lines"].items() if v["z"] <= -z_thr], key=lambda k: out["lines"][k]["z"])
    out["status"] = "ok"
    out["note"] = "Indicative screen (window integrals, per 10⁶ counts); not an identification or quantification."
    return out
