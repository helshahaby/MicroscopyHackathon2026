"""Four-quadrant BSD analysis and BSD-vs-AFM geometry validation (Demo 1 engine).

Physics (first-order model)
---------------------------
For a facet with unit normal n, each annular-quadrant detector k collects a backscatter fraction that depends on the
take-off direction. To first order in surface slope,  Q_k ≈ η(Z)·G_k·(1 + s_k · (−∇z) + …),  where η(Z) is the
composition-dependent backscatter yield, G_k the quadrant gain and s_k a sensitivity vector pointing towards the
detector azimuth. Hence:
  * the quadrant **sum** is dominated by η(Z) (compositional contrast), slope terms cancel to first order;
  * **normalised differences** (Q_a − Q_b)/(Q_a + Q_b) cancel η(Z) and G and are ∝ the slope component along a−b.
No assumption is made about the sign convention of the stored detector azimuths; the effective azimuth of every
quadrant is **measured** by regressing its relative excess on independently measured AFM gradients.

Calibration and validation
--------------------------
The dimensionless BSD contrasts are mapped to physical slopes (µm/µm) with (i) a geometry-prior model whose detector
azimuths come from the stored instrument pipeline and whose only free parameters are two scalar gains, and (ii) a free
linear model. Both are fitted on one set of spatial blocks (checkerboard, block ≫ autocorrelation length) and evaluated
on the complementary blocks; only out-of-fold metrics are used as validation.
Height is obtained by Frankot–Chellappa integration of calibrated slopes and compared with AFM after plane removal
(integration constants and global tilt are not observable from slopes).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from scipy import ndimage as ndi
from scipy import stats

QUADS = ("NE", "NW", "SE", "SW")
NOMINAL_COMPASS = {"NE": 45.0, "NW": 135.0, "SW": 225.0, "SE": 315.0}
AFM_TIP_HALF_ANGLE_DEG = 35.0     # from probe metadata (QDM-S300-nano)


# ------------------------------------------------------------------------------------------------ signals
def quadrant_signals(q: dict[str, np.ndarray], eps: float = 1e-9) -> dict:
    """Gain-normalised quadrant signals, sum, and normalised directional contrasts.

    Gain normalisation divides each quadrant by its field median (assumes the four detectors see the same mean
    signal over the field — a flat-field assumption, recorded in the output).
    """
    gains = {k: float(np.nanmedian(q[k])) for k in QUADS}
    qn = {k: np.asarray(q[k], np.float64) / gains[k] for k in QUADS}
    tot = qn["NE"] + qn["NW"] + qn["SE"] + qn["SW"]
    bad = ~np.isfinite(tot) | (np.abs(tot) < eps)
    with np.errstate(divide="ignore", invalid="ignore"):
        def nd(a, b):
            d = a + b
            r = (a - b) / d
            r[~np.isfinite(r) | (np.abs(d) < eps)] = np.nan
            return r
        out = {
            "gains": gains,
            "S": np.where(bad, np.nan, tot / 4.0),
            "S_raw": sum(np.asarray(q[k], np.float64) for k in QUADS),
            # diagonal normalised differences (independent of any compass convention)
            "D_NE_SW": nd(qn["NE"], qn["SW"]),
            "D_NW_SE": nd(qn["NW"], qn["SE"]),
            # axis contrasts under the *nominal* naming (E = image right, N = image up) — checked empirically
            "Dx_nominal": np.where(bad, np.nan, ((qn["NE"] + qn["SE"]) - (qn["NW"] + qn["SW"])) / tot),
            "Dy_nominal": np.where(bad, np.nan, ((qn["NE"] + qn["NW"]) - (qn["SE"] + qn["SW"])) / tot),
            # saddle term: insensitive to tilt at first order → control signal
            "D_saddle": np.where(bad, np.nan, ((qn["NE"] + qn["SW"]) - (qn["NW"] + qn["SE"])) / tot),
            "relative_excess": {k: np.where(bad, np.nan, 4.0 * qn[k] / tot - 1.0) for k in QUADS},
            "normalisation": "each quadrant divided by its field median (flat-field assumption)",
        }
    return out


def smooth_nan(a: np.ndarray, sigma_px: float) -> np.ndarray:
    a = np.asarray(a, np.float64)
    m = np.isfinite(a)
    if sigma_px <= 0:
        return a.copy()
    num = ndi.gaussian_filter(np.where(m, a, 0.0), sigma_px)
    den = ndi.gaussian_filter(m.astype(np.float64), sigma_px)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[den < 0.5] = np.nan
    return out


# ------------------------------------------------------------------------------------------------ metrics
def metrics(pred: np.ndarray, truth: np.ndarray, mask: Optional[np.ndarray] = None, max_n: int = 200_000,
            seed: int = 0) -> dict:
    """Pearson, Spearman, R² (1 − SSres/SStot, no refit), MAE, RMSE, OLS slope truth~pred. Units = truth units."""
    p = np.asarray(pred, float)
    t = np.asarray(truth, float)
    m = np.isfinite(p) & np.isfinite(t)
    if mask is not None:
        m &= mask
    n = int(m.sum())
    if n < 30:
        return {"n": n, "status": "insufficient overlap"}
    pv, tv = p[m], t[m]
    if n > max_n:  # Spearman on a fixed-seed subsample for speed (deterministic)
        idx = np.random.default_rng(seed).choice(n, max_n, replace=False)
        sp = stats.spearmanr(pv[idx], tv[idx]).statistic
    else:
        sp = stats.spearmanr(pv, tv).statistic
    res = tv - pv
    ss_res = float((res ** 2).sum())
    ss_tot = float(((tv - tv.mean()) ** 2).sum())
    slope, intercept = np.polyfit(pv, tv, 1)
    return {"n": n, "pearson": float(np.corrcoef(pv, tv)[0, 1]), "spearman": float(sp),
            "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
            "mae": float(np.abs(res).mean()), "rmse": float(np.sqrt((res ** 2).mean())),
            "ols_slope_truth_on_pred": float(slope), "ols_intercept": float(intercept),
            "truth_std": float(tv.std()), "pred_std": float(pv.std())}


def effective_sample_size(n: int, corr_length_px: float) -> int:
    """Approximate independent samples for spatially autocorrelated maps (n / correlation area)."""
    return int(max(n / max(np.pi * corr_length_px ** 2, 1.0), 2))


def correlation_length_px(a: np.ndarray, mask: np.ndarray) -> float:
    """Radius where the isotropic autocorrelation of a (masked, demeaned) map drops below 1/e."""
    x = np.where(mask & np.isfinite(a), a - np.nanmean(a[mask]), 0.0)
    F = np.fft.rfft2(x, s=(2 * x.shape[0], 2 * x.shape[1]))
    ac = np.fft.irfft2(np.abs(F) ** 2)
    ac = ac / ac[0, 0]
    prof = ac[0, : x.shape[1] // 2]
    below = np.where(prof < np.exp(-1))[0]
    return float(below[0]) if len(below) else float(x.shape[1] // 2)


# ------------------------------------------------------------------------------------------------ detector geometry
def empirical_azimuths(rel_excess: dict[str, np.ndarray], gx: np.ndarray, gy: np.ndarray, mask: np.ndarray) -> dict:
    """Regress each quadrant's relative excess on AFM gradients:  r_k = a·gx + b·gy + c.

    Image coordinates: x → right, y → down.  A facet whose downhill direction points towards a detector appears
    brighter in it, so the detector compass azimuth (math convention, y up, 0° = image right, 90° = image up) is
    ψ = atan2(b, −a) (direction of −∇z with y flipped).
    """
    out = {}
    for k in QUADS:
        r = rel_excess[k]
        m = mask & np.isfinite(r) & np.isfinite(gx) & np.isfinite(gy)
        A = np.stack([gx[m], gy[m], np.ones(m.sum())], 1)
        (a, b, c), *_ = np.linalg.lstsq(A, r[m], rcond=None)
        pred = A @ np.array([a, b, c])
        r2 = 1 - ((r[m] - pred) ** 2).sum() / ((r[m] - r[m].mean()) ** 2).sum()
        psi = float(np.degrees(np.arctan2(b, -a)) % 360)
        out[k] = {"coef_gx": float(a), "coef_gy": float(b), "sensitivity_per_unit_slope": float(np.hypot(a, b)),
                  "empirical_compass_azimuth_deg": psi, "nominal_compass_azimuth_deg": NOMINAL_COMPASS[k],
                  "deviation_from_nominal_deg": float(((psi - NOMINAL_COMPASS[k] + 180) % 360) - 180),
                  "r2": float(r2)}
    return out


# ------------------------------------------------------------------------------------------------ calibration
def physical_slope_features(rel_excess: dict[str, np.ndarray], azimuths_deg: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Slope features from detector geometry only.

    With r_k ≈ κ·u_k·(downhill direction), u_k = (cos ψ_k, sin ψ_k) in y-up compass coordinates and downhill
    = (−∂z/∂x, +∂z/∂y_img), the least-squares estimate for four detectors is v = (Σ r_k u_k)/2 ≈ κ·(−gx, gy_img).
    Returns (vx, vy) such that gx ≈ κ_x·vx, gy ≈ κ_y·vy with positive κ.
    """
    vx = sum(-rel_excess[k] * np.cos(np.deg2rad(azimuths_deg[k])) for k in QUADS) / 2.0
    vy = sum(rel_excess[k] * np.sin(np.deg2rad(azimuths_deg[k])) for k in QUADS) / 2.0
    return vx, vy


def fit_linear(features: list[np.ndarray], target: np.ndarray, mask: np.ndarray, clip_mad: float = 6.0):
    X = np.stack([f[mask] for f in features] + [np.ones(mask.sum())], 1)
    y = target[mask]
    keep = np.isfinite(X).all(1) & np.isfinite(y)
    X, y = X[keep], y[keep]
    med = np.median(y)
    mad = np.median(np.abs(y - med)) * 1.4826 + 1e-12
    inl = np.abs(y - med) < clip_mad * mad
    coef, *_ = np.linalg.lstsq(X[inl], y[inl], rcond=None)
    return coef


def apply_linear(features: list[np.ndarray], coef: np.ndarray) -> np.ndarray:
    out = np.full(features[0].shape, coef[-1], dtype=np.float64)
    for f, c in zip(features, coef[:-1]):
        out = out + c * f
    return out


def frankot_chellappa(gx: np.ndarray, gy: np.ndarray, px: float) -> np.ndarray:
    """Least-squares integrable surface from slopes (Frankot & Chellappa 1988) with mirror extension."""
    gx = np.nan_to_num(np.asarray(gx, float))
    gy = np.nan_to_num(np.asarray(gy, float))
    H, W = gx.shape
    gxe = np.block([[gx, -gx[:, ::-1]], [gx[::-1, :], -gx[::-1, ::-1]]])
    gye = np.block([[gy, gy[:, ::-1]], [-gy[::-1, :], -gy[::-1, ::-1]]])
    wx = 2 * np.pi * np.fft.fftfreq(2 * W, d=px)
    wy = 2 * np.pi * np.fft.fftfreq(2 * H, d=px)
    WX, WY = np.meshgrid(wx, wy)
    Gx, Gy = np.fft.fft2(gxe), np.fft.fft2(gye)
    den = WX ** 2 + WY ** 2
    den[0, 0] = 1.0
    Z = (-1j * WX * Gx - 1j * WY * Gy) / den
    Z[0, 0] = 0.0
    return np.real(np.fft.ifft2(Z))[:H, :W]


def remove_plane(z: np.ndarray, mask: np.ndarray) -> np.ndarray:
    yy, xx = np.indices(z.shape)
    m = mask & np.isfinite(z)
    A = np.stack([xx[m], yy[m], np.ones(m.sum())], 1)
    c, *_ = np.linalg.lstsq(A, z[m], rcond=None)
    out = z - (c[0] * xx + c[1] * yy + c[2])
    out[~np.isfinite(z)] = np.nan
    return out


def local_correlation(a: np.ndarray, b: np.ndarray, sigma_px: float) -> np.ndarray:
    """Gaussian-windowed Pearson correlation map (NaN-aware)."""
    m = (np.isfinite(a) & np.isfinite(b)).astype(float)
    A = np.where(m > 0, a, 0.0)
    B = np.where(m > 0, b, 0.0)
    g = lambda x: ndi.gaussian_filter(x, sigma_px)
    w = g(m) + 1e-12
    ma, mb = g(A) / w, g(B) / w
    cov = g(A * B) / w - ma * mb
    va = g(A * A) / w - ma ** 2
    vb = g(B * B) / w - mb ** 2
    r = cov / np.sqrt(np.maximum(va * vb, 1e-20))
    r[w < 0.5] = np.nan
    return np.clip(r, -1, 1)


# ------------------------------------------------------------------------------------------------ main analysis
@dataclass
class BSDvsAFMResult:
    pixel_um: float
    rect: tuple[int, int, int, int]                         # r0, r1, c0, c1 on reference grid
    gains: dict
    azimuths: dict
    raw_correlations: dict
    folds: list[dict]
    height_validation: dict
    vendor_sfs_validation: dict
    sum_signal_vs_height: dict
    saddle_control: dict
    agreement_regions: list[dict]
    agreement_summary: dict
    registration_sensitivity: dict
    repeatability: dict
    maps: dict = field(default_factory=dict)                 # arrays for visualisation (not serialised)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "maps"}
        return d


def analyse_bsd_vs_afm(quads: dict[str, np.ndarray], afm_on_grid: np.ndarray, pixel_um: float,
                       vendor_sfs: Optional[np.ndarray] = None, exclude_mask: Optional[np.ndarray] = None,
                       afm_shift_fn: Optional[Callable[[float, float], np.ndarray]] = None,
                       registration_sigma_um: float = 0.0, smooth_um: float = 0.10,
                       repeatability: Optional[dict] = None, azimuths_deg: Optional[dict] = None,
                       block_um: float = 3.0) -> BSDvsAFMResult:
    """Full BSD-vs-AFM comparison on the reference (SE/BSD) grid.

    ``afm_on_grid``: registered AFM height (µm) on the BSD grid, NaN outside the AFM field.
    ``exclude_mask``: optional pixels excluded from calibration (e.g. inclusion interior) — reported separately.
    """
    notes = []
    sp = smooth_um / pixel_um
    sig = quadrant_signals(quads)
    fin_afm = np.isfinite(afm_on_grid)
    fin_bsd = np.isfinite(sig["S"])
    rows = np.where((fin_afm & fin_bsd).any(1))[0]
    cols = np.where((fin_afm & fin_bsd).any(0))[0]
    if len(rows) < 50 or len(cols) < 50:
        raise ValueError("Insufficient BSD/AFM overlap for comparison.")
    m3 = 4
    r0, r1, c0, c1 = rows[0] + m3, rows[-1] - m3, cols[0] + m3, cols[-1] - m3
    sl = (slice(r0, r1 + 1), slice(c0, c1 + 1))
    z = afm_on_grid[sl].astype(float)
    zf = np.where(np.isfinite(z), z, np.nanmedian(z))
    zs = smooth_nan(z, sp)
    gy, gx = np.gradient(np.where(np.isfinite(zs), zs, np.nanmedian(zs)), pixel_um, pixel_um)
    feats = {k: smooth_nan(sig[k][sl], sp) for k in ("D_NE_SW", "D_NW_SE", "D_saddle", "Dx_nominal", "Dy_nominal", "S")}
    rel = {k: smooth_nan(sig["relative_excess"][k][sl], sp) for k in QUADS}
    valid = np.isfinite(z) & np.isfinite(feats["D_NE_SW"]) & np.isfinite(feats["D_NW_SE"]) & np.isfinite(gx)
    excl = np.zeros_like(valid) if exclude_mask is None else exclude_mask[sl].astype(bool)
    calib_mask = valid & ~excl

    # 1. empirical detector azimuths
    az = empirical_azimuths(rel, gx, gy, calib_mask)

    # 2. raw (uncalibrated, scale-free) correlations of BSD contrasts with AFM slope components
    raw = {}
    for fk in ("D_NE_SW", "D_NW_SE", "Dx_nominal", "Dy_nominal", "D_saddle", "S"):
        raw[fk] = {"vs_gx": metrics(feats[fk], gx, calib_mask)["pearson"],
                   "vs_gy": metrics(feats[fk], gy, calib_mask)["pearson"],
                   "vs_height": metrics(feats[fk], z, calib_mask)["pearson"]}
    corr_len = correlation_length_px(gx, calib_mask)

    # 3. spatial block cross-validation (checkerboard of blocks ≫ autocorrelation length) of two slope models:
    #    (i)  geometry prior: detector azimuths from the *stored instrument pipeline* (no AFM information),
    #         only scalar gains κx, κy are learned from AFM on training blocks;
    #    (ii) free linear model on the three independent normalised contrasts (8 parameters).
    H, W = z.shape
    yy, xx = np.indices(z.shape)
    bpx = max(int(round(block_um / pixel_um)), 10)
    parity = ((yy // bpx) + (xx // bpx)) % 2 == 0
    vx, vy = physical_slope_features(rel, azimuths_deg) if azimuths_deg else (None, None)
    F3 = [feats["D_NE_SW"], feats["D_NW_SE"], feats["D_saddle"]]
    models = {}
    for model in (["geometry_prior"] if vx is not None else []) + ["free_linear_3feature"]:
        pred_gx = np.full(z.shape, np.nan)
        pred_gy = np.full(z.shape, np.nan)
        folds = []
        for name, train in (("A→B", parity), ("B→A", ~parity)):
            test = ~train
            if model == "geometry_prior":
                kx = fit_linear([vx], gx, calib_mask & train)
                ky = fit_linear([vy], gy, calib_mask & train)
                pgx, pgy = apply_linear([vx], kx), apply_linear([vy], ky)
                coef = {"kappa_x": kx.tolist(), "kappa_y": ky.tolist()}
            else:
                cx = fit_linear(F3, gx, calib_mask & train)
                cy = fit_linear(F3, gy, calib_mask & train)
                pgx, pgy = apply_linear(F3, cx), apply_linear(F3, cy)
                coef = {"coef_gx": cx.tolist(), "coef_gy": cy.tolist()}
            pred_gx[test] = pgx[test]
            pred_gy[test] = pgy[test]
            mx_ = metrics(pgx, gx, valid & test & ~excl)
            folds.append({"fold": name, "coefficients": coef, "test_gx": mx_,
                          "test_gy": metrics(pgy, gy, valid & test & ~excl),
                          "n_eff_test": effective_sample_size(mx_.get("n", 0), corr_len)})
        pooled = {"gx": metrics(pred_gx, gx, valid & ~excl), "gy": metrics(pred_gy, gy, valid & ~excl)}
        if excl.any():
            pooled["gx_excluded_region"] = metrics(pred_gx, gx, valid & excl)
            pooled["gy_excluded_region"] = metrics(pred_gy, gy, valid & excl)
        models[model] = {"folds": folds, "pooled_out_of_fold": pooled, "pred_gx": pred_gx, "pred_gy": pred_gy}
    primary = "geometry_prior" if "geometry_prior" in models else "free_linear_3feature"
    pred_gx, pred_gy = models[primary]["pred_gx"], models[primary]["pred_gy"]
    folds = [{"model": m, "folds": v["folds"], "pooled_out_of_fold": v["pooled_out_of_fold"]} for m, v in models.items()]

    # 4. height from out-of-fold calibrated slopes (Frankot–Chellappa) vs AFM, plane removed over the overlap
    h_bsd = frankot_chellappa(np.nan_to_num(pred_gx), np.nan_to_num(pred_gy), pixel_um)
    h_bsd_lv = remove_plane(np.where(valid, h_bsd, np.nan), valid & ~excl)
    z_lv = remove_plane(np.where(valid, zs, np.nan), valid & ~excl)
    hv = {"model": primary, "all_valid_excluding_mask": metrics(h_bsd_lv, z_lv, valid & ~excl),
          "all_valid": metrics(h_bsd_lv, z_lv, valid)}
    if excl.any():
        hv["excluded_region_only"] = metrics(h_bsd_lv, z_lv, valid & excl)
    # local relief: low-frequency integration drift is not observable from noisy slopes, so heights are also
    # compared after a Gaussian high-pass (λ ≈ 3 µm) — reported in addition to, not instead of, plane removal.
    def _hp(a, sig_um=3.0):
        f = np.isfinite(a)
        b = smooth_nan(a, sig_um / pixel_um)
        out_ = a - b
        out_[~f] = np.nan
        return out_
    h_hp, z_hp = _hp(h_bsd_lv), _hp(z_lv)
    hv["local_relief_highpass_3um_excluding_mask"] = metrics(h_hp, z_hp, valid & ~excl)
    hv["local_relief_highpass_3um_all"] = metrics(h_hp, z_hp, valid)
    # relative (scale-free) agreement: is the BSD estimate correctly ordering raised/recessed areas?
    hv["sign_agreement_fraction"] = float(np.mean(np.sign(h_bsd_lv[valid & ~excl]) == np.sign(z_lv[valid & ~excl])))

    # 5. vendor shape-from-shading (BSD-only physical model, no AFM information) vs AFM
    vend = {}
    v_lv = None
    if vendor_sfs is not None:
        v = smooth_nan(vendor_sfs[sl], sp)
        v_lv = remove_plane(v, valid)
        z_all = remove_plane(zs, valid)
        vend = {"absolute_um": metrics(v_lv, z_all, valid & ~excl),
                "absolute_um_including_excluded": metrics(v_lv, z_all, valid),
                "note": "Both plane-levelled over the overlap; vendor heights used as stored (labelled µm)."}
        gyv, gxv = np.gradient(np.where(np.isfinite(v), v, np.nanmedian(v)), pixel_um, pixel_um)
        vend["slope_gx"] = metrics(gxv, gx, valid & ~excl)
        vend["slope_gy"] = metrics(gyv, gy, valid & ~excl)

    # 6. sum signal vs height and control
    sumh = {"S_vs_height_pearson": raw["S"]["vs_height"],
            "S_vs_slope_magnitude_pearson": metrics(feats["S"], np.hypot(gx, gy), calib_mask).get("pearson")}
    saddle = {"D_saddle_vs_gx": raw["D_saddle"]["vs_gx"], "D_saddle_vs_gy": raw["D_saddle"]["vs_gy"],
              "interpretation": ("(NE+SW)−(NW+SE) is tilt-insensitive only if NE/SW and NW/SE are opposite detectors; "
                                 "a strong correlation shows they are not (see empirical azimuths).")}

    # 7. agreement classification: agree / disagree / not testable (missing signal is never called disagreement)
    lc_x = local_correlation(pred_gx, gx, 1.0 / pixel_um)
    lc_y = local_correlation(pred_gy, gy, 1.0 / pixel_um)
    slope_err = np.hypot(pred_gx - gx, pred_gy - gy)
    agree = 0.5 * (lc_x + lc_y)
    slope_mag = np.hypot(gx, gy)
    tip_limit = np.tan(np.deg2rad(90 - AFM_TIP_HALF_ANGLE_DEG))
    # BSD slope noise floor: pixel-to-pixel (white) noise of the unsmoothed slope features, propagated through the
    # Gaussian smoothing (σ_s = σ / (2·√π·σ_px)) and the fitted gain κ.  Interpolation correlations are neglected.
    if vx is not None:
        rel_raw = {k: sig["relative_excess"][k][sl] for k in QUADS}
        fx, fy = physical_slope_features(rel_raw, azimuths_deg)
        kap = np.mean([abs(fo["coefficients"]["kappa_x"][0]) + abs(fo["coefficients"]["kappa_y"][0])
                       for fo in models["geometry_prior"]["folds"]]) / 2
    else:
        fx, fy, kap = feats["D_NE_SW"], feats["D_NW_SE"], 1.0
    def _white_noise(a):
        d = np.diff(a, axis=1)
        d = d[np.isfinite(d)]
        return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)
    noise_feat = float(np.hypot(_white_noise(fx), _white_noise(fy)))
    noise_floor = float(kap * noise_feat / (2 * np.sqrt(np.pi) * max(sp, 0.5)))
    local_relief = np.sqrt(np.maximum(smooth_nan(slope_mag ** 2, 1.0 / pixel_um), 0))
    testable = valid & (local_relief > 2.0 * noise_floor)
    cls = np.full(z.shape, 0, np.int8)            # 0 invalid, 1 not testable, 2 disagree, 3 weak, 4 agree
    cls[valid] = 1
    cls[testable & (agree < 0.3)] = 2
    cls[testable & (agree >= 0.3) & (agree < 0.6)] = 3
    cls[testable & (agree >= 0.6)] = 4
    agreement_summary = {"noise_floor_slope": noise_floor,
                         "fraction_not_testable": float((cls == 1).sum() / max(valid.sum(), 1)),
                         "fraction_disagree": float((cls == 2).sum() / max(valid.sum(), 1)),
                         "fraction_weak": float((cls == 3).sum() / max(valid.sum(), 1)),
                         "fraction_agree": float((cls == 4).sum() / max(valid.sum(), 1)),
                         "definition": ("1-µm Gaussian-window Pearson r of predicted vs AFM slopes; testable where local "
                                        "RMS AFM slope > 2× BSD slope noise floor; agree r≥0.6, weak 0.3–0.6, disagree <0.3")}
    disagree = ndi.binary_opening(cls == 2, iterations=3)
    lab, n = ndi.label(disagree)
    regions = []
    S_edge = smooth_nan(np.hypot(*np.gradient(np.nan_to_num(sig["S"][sl], nan=np.nanmedian(sig["S"])))), sp)
    se_thr = np.nanpercentile(S_edge, 95)
    for i in range(1, n + 1):
        rm = lab == i
        area_um2 = rm.sum() * pixel_um ** 2
        if area_um2 < 0.2:
            continue
        cy_, cx_ = ndi.center_of_mass(rm)
        reasons = {
            "compositional_edge_fraction": float((S_edge[rm] > se_thr).mean()),
            "steep_slope_beyond_tip_limit_fraction": float((slope_mag[rm] > tip_limit).mean()),
            "registration_height_error_um": float(np.nanmedian(slope_mag[rm]) * registration_sigma_um),
            "registration_slope_feature_ratio": float(registration_sigma_um / max(pixel_um, 1e-9) / max(corr_len, 1)),
            "excluded_region_fraction": float(excl[rm].mean()),
            "relief_to_noise": float(np.nanmedian(local_relief[rm]) / noise_floor) if noise_floor > 0 else float("nan"),
        }
        likely = []
        if reasons["compositional_edge_fraction"] > 0.3 or reasons["excluded_region_fraction"] > 0.3:
            likely.append("compositional contrast / material edge not captured by the slope model")
        if reasons["steep_slope_beyond_tip_limit_fraction"] > 0.1:
            likely.append("slopes beyond AFM tip half-angle limit (tip convolution) or BSD shadowing")
        if reasons["registration_slope_feature_ratio"] > 0.5:
            likely.append("registration σ comparable to the width of slope features (thin scratches)")
        if reasons["relief_to_noise"] < 3:
            likely.append("relief only marginally above BSD slope noise floor")
        if not likely:
            likely.append("unexplained — candidate for follow-up")
        regions.append({"region_id": f"D1-{i:03d}", "centroid_px_ref": [float(cx_ + c0), float(cy_ + r0)],
                        "area_um2": float(area_um2), "mean_local_r": float(np.nanmean(agree[rm])),
                        "median_slope_error": float(np.nanmedian(slope_err[rm])),
                        "median_afm_slope": float(np.nanmedian(slope_mag[rm])), "diagnostics": reasons,
                        "possible_reasons": likely})
    regions.sort(key=lambda r: -r["area_um2"])

    # 8. registration sensitivity: rerun held-out slope metrics with AFM shifted by ±σ
    regsens = {"sigma_um": registration_sigma_um, "perturbations": []}
    if afm_shift_fn is not None and registration_sigma_um > 0:
        for dx, dy in ((registration_sigma_um, 0), (-registration_sigma_um, 0), (0, registration_sigma_um),
                       (0, -registration_sigma_um)):
            zp = smooth_nan(afm_shift_fn(dx, dy)[sl], sp)
            gyp, gxp = np.gradient(np.where(np.isfinite(zp), zp, np.nanmedian(zp)), pixel_um, pixel_um)
            mm = valid & ~excl & np.isfinite(zp)
            regsens["perturbations"].append({"dx_um": dx, "dy_um": dy,
                                             "gx_pearson": metrics(pred_gx, gxp, mm).get("pearson"),
                                             "gy_pearson": metrics(pred_gy, gyp, mm).get("pearson")})
        px_ = [p["gx_pearson"] for p in regsens["perturbations"]]
        py_ = [p["gy_pearson"] for p in regsens["perturbations"]]
        regsens["gx_pearson_range"] = [float(min(px_)), float(max(px_))]
        regsens["gy_pearson_range"] = [float(min(py_)), float(max(py_))]

    maps = {"S": sig["S"][sl], "D_NE_SW": feats["D_NE_SW"], "D_NW_SE": feats["D_NW_SE"], "D_saddle": feats["D_saddle"],
            "Dx_nominal": feats["Dx_nominal"], "Dy_nominal": feats["Dy_nominal"],
            "afm_height": z, "afm_height_levelled": z_lv, "afm_gx": gx, "afm_gy": gy,
            "bsd_pred_gx": pred_gx, "bsd_pred_gy": pred_gy, "bsd_height_levelled": h_bsd_lv, "block_parity": parity,
            "vendor_sfs_levelled": v_lv, "local_agreement": agree, "agreement_class": cls, "slope_error": slope_err,
            "disagreement_labels": lab, "exclude": excl}
    if excl.any():
        notes.append(f"{excl.sum()} px excluded from calibration (material-specific mask); metrics for them reported separately.")
    notes.append(f"Slope maps smoothed with σ = {smooth_um} µm before comparison (common resolution).")
    notes.append(f"Autocorrelation length of AFM gx ≈ {corr_len:.0f} px; effective independent samples reported per fold.")
    return BSDvsAFMResult(pixel_um, (int(r0), int(r1), int(c0), int(c1)), sig["gains"], az, raw, folds, hv, vend, sumh,
                          saddle, regions, agreement_summary, regsens, repeatability or {}, maps, notes)
