"""Multimodal registration.

Model
-----
All channels are placed in stage (world) coordinates from their sidecar geometry (the *metadata prior*).
A registration estimates a correction transform ``T`` (world → world) such that a world point ``p`` in the reference
frame corresponds to ``T(p)`` in the moving channel's stage coordinates.  ``T`` is a similarity transform;
by default only translation is estimated, with scale fixed by verified pixel sizes and rotation fixed at the stored 0°.
Scale/rotation refinement is evaluated explicitly and only adopted when it measurably improves the match.

Similarity measure
------------------
Masked normalised cross-correlation (Padfield 2012, IEEE TIP 21:2706) evaluated for every integer shift by FFT,
on pre-processed representations (high-pass intensity or gradient magnitude) so that slowly varying shading and
modality-specific offsets do not dominate.  Mutual information is reported as an independent, modality-robust check.

Quality / uncertainty
---------------------
* peak NCC, robust z-score of the peak against the NCC surface, ratio to the best secondary peak;
* bootstrap over sub-patches of the moving image (each re-registered in a local window) → spread of shifts (µm);
* status ``reliable`` / ``uncertain`` / ``failed`` from documented thresholds.  Failures are reported, never forced.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np
from scipy import ndimage as ndi

from ..ingestion.loaders import Channel
from ..ingestion.metadata import FrameGeometry

# Documented decision thresholds
RELIABLE_Z = 8.0          # robust z-score of the NCC peak
RELIABLE_RATIO = 1.25     # main peak / best secondary peak (outside exclusion radius)
RELIABLE_NCC = 0.25
RELIABLE_BOOT_SIGMA_PX = 3.0   # bootstrap spread in working pixels ...
RELIABLE_BOOT_SIGMA_FOV = 0.015  # ... or 1.5 % of the moving field of view, whichever is larger
MIN_OVERLAP_FRAC = 0.15


# ------------------------------------------------------------------------------------------------ resampling
def world_grid(geom: FrameGeometry, shape: Optional[tuple[int, int]] = None):
    ny, nx = shape or (geom.ny, geom.nx)
    sx = (geom.x_end - geom.x_start) / max(nx - 1, 1)
    sy = (geom.y_end - geom.y_start) / max(ny - 1, 1)
    xs = geom.x_start + np.arange(nx) * sx
    ys = geom.y_start + np.arange(ny) * sy
    return xs, ys


def resample_to_frame(src: np.ndarray, src_geom: FrameGeometry, ref_geom: FrameGeometry,
                      ref_shape: Optional[tuple[int, int]] = None, transform: Optional[np.ndarray] = None,
                      order: int = 1) -> np.ndarray:
    """Sample ``src`` on the reference pixel grid.  ``transform``: 3×3 world→world (ref → src) correction.

    Returns float64 array with NaN outside the source field.  The source array is never modified.
    """
    xs, ys = world_grid(ref_geom, ref_shape)
    X, Y = np.meshgrid(xs, ys)
    if transform is not None:
        P = np.stack([X.ravel(), Y.ravel(), np.ones(X.size)])
        Q = transform @ P
        X = Q[0].reshape(X.shape)
        Y = Q[1].reshape(Y.shape)
    col = (X - src_geom.x_start) / src_geom.pixel_x_um
    row = (Y - src_geom.y_start) / src_geom.pixel_y_um
    a = np.asarray(src, dtype=np.float64)
    finite = np.isfinite(a)
    filled = np.where(finite, a, np.nanmean(a) if finite.any() else 0.0)
    out = ndi.map_coordinates(filled, [row, col], order=order, mode="constant", cval=np.nan)
    valid = ndi.map_coordinates(finite.astype(np.float64), [row, col], order=1, mode="constant", cval=0.0)
    inside = (row >= -0.5) & (row <= a.shape[0] - 0.5) & (col >= -0.5) & (col <= a.shape[1] - 0.5)
    out[(valid < 0.99) | ~inside] = np.nan
    return out


def translation_matrix(dx_um: float, dy_um: float) -> np.ndarray:
    return np.array([[1.0, 0, dx_um], [0, 1.0, dy_um], [0, 0, 1.0]])


def similarity_matrix(scale: float, rot_deg: float, dx_um: float, dy_um: float, center: tuple[float, float]) -> np.ndarray:
    """Similarity about a world-space centre, followed by translation."""
    c, s = np.cos(np.deg2rad(rot_deg)), np.sin(np.deg2rad(rot_deg))
    cx, cy = center
    A = np.array([[scale * c, -scale * s], [scale * s, scale * c]])
    t = np.array([cx, cy]) - A @ np.array([cx, cy]) + np.array([dx_um, dy_um])
    M = np.eye(3)
    M[:2, :2] = A
    M[:2, 2] = t
    return M


# ------------------------------------------------------------------------------------------------ preprocessing
def preprocess(img: np.ndarray, mode: str = "highpass", pixel_um: float = 0.03,
               highpass_um: float = 2.0, smooth_um: float = 0.06) -> tuple[np.ndarray, np.ndarray]:
    """Return (representation, valid mask). NaNs are masked, never imputed into the statistic."""
    a = np.asarray(img, dtype=np.float64)
    mask = np.isfinite(a)
    if not mask.any():
        return np.zeros_like(a), mask
    fill = np.where(mask, a, np.nanmedian(a))
    s_px = max(smooth_um / pixel_um, 0.0)
    if s_px > 0.3:
        fill = ndi.gaussian_filter(fill, s_px)
    if mode == "highpass":
        bg = ndi.gaussian_filter(fill, highpass_um / pixel_um)
        rep = fill - bg
    elif mode == "gradmag":
        gy, gx = np.gradient(fill)
        rep = np.hypot(gx, gy)
        rep = rep - ndi.gaussian_filter(rep, highpass_um / pixel_um)
    elif mode == "raw":
        rep = fill
    else:
        raise ValueError(mode)
    # robust standardisation; clip outliers so single bright artefacts do not dominate NCC
    v = rep[mask]
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826 + 1e-12
    rep = np.clip((rep - med) / mad, -6, 6)
    mask = ndi.binary_erosion(mask, iterations=2)
    rep[~mask] = 0.0
    return rep, mask


# ------------------------------------------------------------------------------------------------ masked NCC
def _xcorr(a: np.ndarray, b: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    Fa = np.fft.rfft2(a, shape)
    Fb = np.fft.rfft2(b, shape)
    return np.fft.irfft2(Fa * np.conj(Fb), shape)


def masked_ncc(fixed: np.ndarray, fmask: np.ndarray, moving: np.ndarray, mmask: np.ndarray,
               min_overlap: int = 1000) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    """Masked NCC for all integer displacements.

    Displacement (dy, dx): moving pixel (i, j) lies on fixed pixel (i+dy, j+dx).
    Returns (ncc, overlap_count, origin) where ``ncc[k, l]`` corresponds to dy = k - origin[0], dx = l - origin[1].
    """
    Hf, Wf = fixed.shape
    Hm, Wm = moving.shape
    shape = (Hf + Hm - 1, Wf + Wm - 1)
    f = np.where(fmask, fixed, 0.0)
    m = np.where(mmask, moving, 0.0)
    fm = fmask.astype(np.float64)
    mm = mmask.astype(np.float64)
    N = _xcorr(fm, mm, shape)
    Sf = _xcorr(f, mm, shape)
    Sm = _xcorr(fm, m, shape)
    Sff = _xcorr(f * f, mm, shape)
    Smm = _xcorr(fm, m * m, shape)
    Sfm = _xcorr(f, m, shape)
    N = np.round(N)
    with np.errstate(divide="ignore", invalid="ignore"):
        num = Sfm - Sf * Sm / N
        den = (Sff - Sf ** 2 / N) * (Smm - Sm ** 2 / N)
        ncc = num / np.sqrt(np.maximum(den, 1e-12))
    bad = (N < min_overlap) | ~np.isfinite(ncc)
    ncc[bad] = np.nan
    # circular → linear indexing: index k covers dy = k for k < Hf, else k - shape[0]
    ncc = np.roll(ncc, (Hm - 1, Wm - 1), axis=(0, 1))
    N = np.roll(N, (Hm - 1, Wm - 1), axis=(0, 1))
    return np.clip(ncc, -1, 1), N, (Hm - 1, Wm - 1)


def _subpixel(ncc: np.ndarray, k: int, l: int) -> tuple[float, float]:
    def para(a, b, c):
        d = a - 2 * b + c
        return 0.0 if not np.isfinite(d) or d >= 0 else 0.5 * (a - c) / d
    dk = para(ncc[k - 1, l], ncc[k, l], ncc[k + 1, l]) if 0 < k < ncc.shape[0] - 1 else 0.0
    dl = para(ncc[k, l - 1], ncc[k, l], ncc[k, l + 1]) if 0 < l < ncc.shape[1] - 1 else 0.0
    return float(np.clip(dk, -0.5, 0.5)), float(np.clip(dl, -0.5, 0.5))


def peak_statistics(ncc: np.ndarray, exclusion_px: int = 15, polarity: str = "positive") -> dict:
    surf = ncc if polarity == "positive" else -ncc
    valid = np.isfinite(surf)
    if not valid.any():
        return {"ok": False}
    s = np.where(valid, surf, -np.inf)
    k, l = np.unravel_index(np.argmax(s), s.shape)
    peak = float(surf[k, l])
    v = surf[valid]
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med)) * 1.4826 + 1e-12)
    s2 = s.copy()
    s2[max(k - exclusion_px, 0):k + exclusion_px + 1, max(l - exclusion_px, 0):l + exclusion_px + 1] = -np.inf
    second = float(np.max(s2)) if np.isfinite(s2).any() else np.nan
    dk, dl = _subpixel(np.where(valid, surf, np.nan), k, l)
    return {"ok": True, "k": int(k), "l": int(l), "sub_k": k + dk, "sub_l": l + dl, "peak": peak,
            "z": (peak - med) / mad, "second": second,
            "ratio": peak / second if second and second > 0 else np.inf}


# ------------------------------------------------------------------------------------------------ MI
def mutual_information(a: np.ndarray, b: np.ndarray, bins: int = 48) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 500:
        return float("nan")
    x, y = a[m], b[m]
    x = np.clip(x, *np.percentile(x, [0.5, 99.5]))
    y = np.clip(y, *np.percentile(y, [0.5, 99.5]))
    h, _, _ = np.histogram2d(x, y, bins=bins)
    p = h / h.sum()
    px = p.sum(1, keepdims=True)
    py = p.sum(0, keepdims=True)
    nz = p > 0
    return float((p[nz] * np.log(p[nz] / (px @ py)[nz])).sum())


def normalized_mutual_information(a: np.ndarray, b: np.ndarray, bins: int = 48) -> float:
    """Studholme NMI = (H(A)+H(B))/H(A,B), in [1, 2]."""
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 500:
        return float("nan")
    x, y = a[m], b[m]
    x = np.clip(x, *np.percentile(x, [0.5, 99.5]))
    y = np.clip(y, *np.percentile(y, [0.5, 99.5]))
    h, _, _ = np.histogram2d(x, y, bins=bins)
    p = h / h.sum()
    def H(q):
        q = q[q > 0]
        return -(q * np.log(q)).sum()
    return float((H(p.sum(1)) + H(p.sum(0))) / H(p))


# ------------------------------------------------------------------------------------------------ result
@dataclass
class RegistrationResult:
    pair: str
    reference: str
    moving: str
    representation: str
    method: str
    status: str                     # reliable | uncertain | failed | by_construction
    world_offset_um: tuple[float, float]       # correction added to stage coordinates (ref→moving)
    transform_world: list                     # 3×3 ref-world → moving-world
    scale: float = 1.0
    rotation_deg: float = 0.0
    peak_ncc: float = float("nan")
    peak_z: float = float("nan")
    peak_ratio: float = float("nan")
    overlap_px: int = 0
    bootstrap_sigma_um: Optional[tuple[float, float]] = None
    bootstrap_n_agree: Optional[int] = None
    bootstrap_n: Optional[int] = None
    nmi_stage: float = float("nan")
    nmi_registered: float = float("nan")
    pixel_um: float = float("nan")
    comparison: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def sigma_um(self) -> float:
        """Scalar registration uncertainty (µm): RSS of bootstrap σx, σy, floored at half a reference pixel."""
        floor = 0.5 * self.pixel_um if np.isfinite(self.pixel_um) else 0.0
        if self.bootstrap_sigma_um is None:
            return float("nan")
        return float(max(np.hypot(*self.bootstrap_sigma_um), floor))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["sigma_um"] = self.sigma_um
        return d


def classify(stats: dict, boot_sigma_px: Optional[float], boot_limit_px: float = RELIABLE_BOOT_SIGMA_PX) -> str:
    if not stats.get("ok"):
        return "failed"
    good_peak = stats["peak"] >= RELIABLE_NCC and stats["z"] >= RELIABLE_Z and stats["ratio"] >= RELIABLE_RATIO
    weak = stats["z"] < 5 or stats["peak"] < 0.1
    if weak:
        return "failed"
    if good_peak and (boot_sigma_px is None or boot_sigma_px <= boot_limit_px):
        return "reliable"
    return "uncertain"


# ------------------------------------------------------------------------------------------------ main entry
def _common_pixel(ref: Channel, target_um: Optional[float]) -> float:
    return target_um or abs(ref.geometry.pixel_x_um)


def _frame_on_pixel(geom: FrameGeometry, px: float) -> tuple[FrameGeometry, tuple[int, int]]:
    nx = int(round(geom.width_um / px)) + 1
    ny = int(round(geom.height_um / px)) + 1
    g = FrameGeometry(geom.x_start, geom.x_start + (nx - 1) * px * np.sign(geom.x_end - geom.x_start),
                      geom.y_start, geom.y_start + (ny - 1) * px * np.sign(geom.y_end - geom.y_start), nx, ny,
                      geom.rotation_deg, geom.source + " (resampled)")
    return g, (ny, nx)


def register_translation(ref: Channel, mov: Channel, representation: str = "highpass",
                         work_pixel_um: Optional[float] = None, highpass_um: float = 2.0,
                         search_um: Optional[float] = None, polarity: str = "auto",
                         prior_offset_um: tuple[float, float] = (0.0, 0.0), n_boot: int = 9,
                         ref_data: Optional[np.ndarray] = None, mov_data: Optional[np.ndarray] = None,
                         mov_scale: float = 1.0, pair_name: Optional[str] = None) -> RegistrationResult:
    """Estimate a world-space translation of ``mov`` relative to ``ref`` (scale fixed from metadata).

    ``mov_scale`` (≠1 only when metadata is demonstrably wrong) rescales the moving frame about its centre.
    ``polarity``: 'positive', 'negative' (contrast inversion between modalities) or 'auto' (larger |peak|).
    """
    if ref.geometry is None or mov.geometry is None:
        return RegistrationResult(pair_name or f"{ref.key}->{mov.key}", ref.key, mov.key, representation,
                                  "masked_ncc_translation", "failed", (np.nan, np.nan), np.eye(3).tolist(),
                                  notes=["Missing geometry; cannot register."])
    px = _common_pixel(ref, work_pixel_um)
    ref_g, ref_shape = _frame_on_pixel(ref.geometry, px)
    rd = ref.data if ref_data is None else ref_data
    md = mov.data if mov_data is None else mov_data
    ref_img = resample_to_frame(rd, ref.geometry, ref_g, ref_shape)
    # moving image on its own frame at the common pixel size (no world placement yet)
    mg = mov.geometry
    if mov_scale != 1.0:
        cx = 0.5 * (mg.x_start + mg.x_end)
        cy = 0.5 * (mg.y_start + mg.y_end)
        mg = FrameGeometry(cx + (mg.x_start - cx) * mov_scale, cx + (mg.x_end - cx) * mov_scale,
                           cy + (mg.y_start - cy) * mov_scale, cy + (mg.y_end - cy) * mov_scale,
                           mg.nx, mg.ny, mg.rotation_deg, mg.source + f" (scale×{mov_scale:.4f})")
    mov_g, mov_shape = _frame_on_pixel(mg, px)
    mov_img = resample_to_frame(md, mg, mov_g, mov_shape)
    fr, fmask = preprocess(ref_img, representation, px, highpass_um)
    mr, mmask = preprocess(mov_img, representation, px, highpass_um)
    min_ov = int(MIN_OVERLAP_FRAC * min(fmask.sum(), mmask.sum()))
    ncc, N, origin = masked_ncc(fr, fmask, mr, mmask, min_overlap=min_ov)
    # displacement predicted by stage coordinates (+prior): moving pixel (0,0) at world (mg.x_start, mg.y_start)
    dx0 = (mov_g.x_start - prior_offset_um[0] - ref_g.x_start) / px
    dy0 = (mov_g.y_start - prior_offset_um[1] - ref_g.y_start) / px
    if search_um is not None:
        r = search_um / px
        kk, ll = np.indices(ncc.shape)
        dy = kk - origin[0]
        dx = ll - origin[1]
        ncc = np.where((np.abs(dy - dy0) <= r) & (np.abs(dx - dx0) <= r), ncc, np.nan)
    if polarity == "auto":
        sp = peak_statistics(ncc, polarity="positive")
        sn = peak_statistics(ncc, polarity="negative")
        stats, pol = (sp, "positive") if sp.get("peak", -9) >= sn.get("peak", -9) else (sn, "negative")
    else:
        pol = polarity
        stats = peak_statistics(ncc, polarity=pol)
    pair = pair_name or f"{ref.key}->{mov.key}"
    if not stats.get("ok"):
        return RegistrationResult(pair, ref.key, mov.key, representation, "masked_ncc_translation", "failed",
                                  (np.nan, np.nan), np.eye(3).tolist(), pixel_um=px, notes=["No valid overlap."])
    dy = stats["sub_k"] - origin[0]
    dx = stats["sub_l"] - origin[1]
    # world correction: ref world point p ↔ moving stage world p + offset
    off_x = (mov_g.x_start - ref_g.x_start) - dx * px
    off_y = (mov_g.y_start - ref_g.y_start) - dy * px
    overlap = int(N[stats["k"], stats["l"]])

    # ---- bootstrap over sub-patches of the moving image (local re-registration)
    shifts = []
    if n_boot and n_boot > 0:
        H, W = mr.shape
        g = int(np.ceil(np.sqrt(n_boot)))
        ph, pw = int(H * 0.5), int(W * 0.5)
        starts_y = np.linspace(0, H - ph, g).astype(int)
        starts_x = np.linspace(0, W - pw, g).astype(int)
        win = int(max(10, 3.0 / px))  # ±3 µm local search
        for sy in starts_y:
            for sx in starts_x:
                sub = mr[sy:sy + ph, sx:sx + pw]
                sm = mmask[sy:sy + ph, sx:sx + pw]
                if sm.mean() < 0.5:
                    continue
                c, Nn, org = masked_ncc(fr, fmask, sub, sm, min_overlap=int(0.3 * sm.sum()))
                kk, ll = np.indices(c.shape)
                pdy = dy + sy
                pdx = dx + sx
                c = np.where((np.abs(kk - org[0] - pdy) <= win) & (np.abs(ll - org[1] - pdx) <= win), c, np.nan)
                st = peak_statistics(c, polarity=pol)
                if st.get("ok") and st["peak"] > 0.1:
                    shifts.append((st["sub_l"] - org[1] - sx - dx, st["sub_k"] - org[0] - sy - dy))
    boot_sigma = None
    n_agree = None
    if len(shifts) >= 3:
        S = np.array(shifts)
        med = np.median(S, 0)
        dist = np.hypot(*(S - med).T)
        agree = dist <= max(3.0, 0.5 / px)
        n_agree = int(agree.sum())
        Sa = S[agree] if agree.sum() >= 2 else S
        boot_sigma = (float(Sa[:, 0].std(ddof=1) * px) if len(Sa) > 1 else 0.0,
                      float(Sa[:, 1].std(ddof=1) * px) if len(Sa) > 1 else 0.0)
    boot_px = None if boot_sigma is None else float(np.hypot(*boot_sigma) / px)
    fov_um = min(mov.geometry.width_um, mov.geometry.height_um) * mov_scale
    status = classify(stats, boot_px, max(RELIABLE_BOOT_SIGMA_PX, RELIABLE_BOOT_SIGMA_FOV * fov_um / px))
    notes = [f"polarity={pol}"]
    if n_agree is not None and n_agree < max(3, 0.5 * len(shifts)):
        status = "uncertain" if status == "reliable" else status
        notes.append(f"only {n_agree}/{len(shifts)} sub-patches agree with the global solution")

    T = translation_matrix(off_x, off_y)
    if mov_scale != 1.0:
        cx = 0.5 * (mov.geometry.x_start + mov.geometry.x_end)
        cy = 0.5 * (mov.geometry.y_start + mov.geometry.y_end)
        # world point in moving *scaled* frame maps back to original stage coords
        S = similarity_matrix(1.0 / mov_scale, 0.0, 0.0, 0.0, (cx, cy))
        T = S @ T
    # NMI before/after on the reference grid (raw intensities)
    stage = resample_to_frame(md, mov.geometry, ref_g, ref_shape)
    reg = resample_to_frame(md, mov.geometry, ref_g, ref_shape, transform=T)
    res = RegistrationResult(
        pair, ref.key, mov.key, representation, "masked_ncc_translation (Padfield FFT), scale fixed from metadata",
        status, (float(off_x), float(off_y)), T.tolist(), mov_scale, 0.0, float(stats["peak"]) * (1 if pol == "positive" else -1),
        float(stats["z"]), float(stats["ratio"]), overlap, boot_sigma, n_agree, len(shifts) if shifts else 0,
        normalized_mutual_information(ref_img, stage), normalized_mutual_information(ref_img, reg), px, notes=notes)
    return res


def apply_registration(mov: Channel, ref: Channel, result: Optional[RegistrationResult], order: int = 1) -> np.ndarray:
    """Resample a moving channel onto the reference grid using a registration result (or stage coordinates)."""
    T = None if result is None else np.array(result.transform_world)
    return resample_to_frame(mov.data, mov.geometry, ref.geometry, ref.shape, transform=T, order=order)


def landmark_offset_um(ref_geom: FrameGeometry, ref_px_xy: tuple[float, float], mov_geom: FrameGeometry,
                       mov_px_xy: tuple[float, float]) -> tuple[float, float]:
    """World-space correction implied by a landmark correspondence (ref pixel ↔ moving pixel)."""
    rx, ry = ref_geom.pixel_to_world(*ref_px_xy)
    mx, my = mov_geom.pixel_to_world(*mov_px_xy)
    return mx - rx, my - ry
