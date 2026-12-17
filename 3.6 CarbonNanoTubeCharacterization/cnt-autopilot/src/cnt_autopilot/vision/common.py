"""Shared image operations: normalization, multi-scale dark-ridge detection, straight-segment extraction, and
perpendicular-profile sampling. All lengths handed in are in pixels unless named *_nm.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import hessian_matrix, hessian_matrix_eigvals
from skimage.morphology import skeletonize
from skimage.transform import probabilistic_hough_line


def normalize(image: np.ndarray, flat_sigma_px: float = 64.0) -> np.ndarray:
    """Counts -> relative intensity: divide by a heavily smoothed copy (removes beam fall-off, film/hole steps on
    large scales), so 1 is the local background. Robust to zero-count pixels."""
    im = np.asarray(image, np.float64)
    flat = ndi.gaussian_filter(im, flat_sigma_px, mode="reflect")
    return im / np.maximum(flat, 1e-6 * max(im.mean(), 1e-9))


def noise_level(rel: np.ndarray) -> float:
    """Robust per-pixel noise sigma from the Laplacian-of-pixels MAD (dominated by shot noise, not structure)."""
    lap = rel[1:-1, 1:-1] * 4 - rel[:-2, 1:-1] - rel[2:, 1:-1] - rel[1:-1, :-2] - rel[1:-1, 2:]
    return float(1.4826 * np.median(np.abs(lap - np.median(lap))) / np.sqrt(20))


def dark_ridge(rel: np.ndarray, sigma_px: float) -> np.ndarray:
    """Scale-normalized dark-ridge strength (>0 on dark lines of width ~ sigma).

    On the darkness map d = -rel a dark line is a bright ridge: the Hessian eigenvalue across it is strongly
    negative. Strength = sigma^2 * max(-l2 - |l1|, 0), l2 the most negative eigenvalue."""
    H = hessian_matrix(-rel, sigma=sigma_px, order="rc", use_gaussian_derivatives=False)
    l1, l2 = hessian_matrix_eigvals(H)  # l1 >= l2
    return sigma_px ** 2 * np.maximum(-l2 - np.abs(l1), 0.0)


@dataclass
class Segment:
    """A straight piece of a dark line, pixel coordinates (row, col)."""

    p0: np.ndarray
    p1: np.ndarray
    scale_px: float
    strength: float

    @property
    def length(self) -> float:
        return float(np.hypot(*(self.p1 - self.p0)))

    @property
    def direction(self) -> np.ndarray:
        v = self.p1 - self.p0
        return v / max(np.hypot(*v), 1e-9)

    @property
    def normal(self) -> np.ndarray:
        t = self.direction
        return np.array([-t[1], t[0]])

    @property
    def mid(self) -> np.ndarray:
        return 0.5 * (self.p0 + self.p1)


def ridge_segments(rel: np.ndarray, sigma_px: float, min_len_px: float, z_thresh: float = 4.0, max_gap_px: float = 3.0,
                   border_px: int = 4, seed: int = 0) -> list[Segment]:
    """Straight segments along dark ridges at one scale: threshold the ridge strength against its robust noise
    floor, thin to a skeleton, then probabilistic Hough (deterministic seed)."""
    s = dark_ridge(rel, sigma_px)
    med = np.median(s)
    mad = 1.4826 * np.median(np.abs(s - med)) + 1e-12
    mask = s > med + z_thresh * mad
    mask = ndi.binary_opening(mask, iterations=1) if sigma_px >= 2 else mask
    mask[:border_px], mask[-border_px:], mask[:, :border_px], mask[:, -border_px:] = False, False, False, False
    if mask.sum() < min_len_px:
        return []
    sk = skeletonize(mask)
    lines = probabilistic_hough_line(sk, threshold=max(5, int(min_len_px / 3)), line_length=int(min_len_px), line_gap=int(max_gap_px), rng=seed)
    out = []
    for (c0, r0), (c1, r1) in lines:
        p0, p1 = np.array([r0, c0], float), np.array([r1, c1], float)
        n = int(max(np.hypot(*(p1 - p0)), 2))
        rr = np.linspace(p0[0], p1[0], n)
        cc = np.linspace(p0[1], p1[1], n)
        st = float(ndi.map_coordinates(s, [rr, cc], order=1).mean())
        out.append(Segment(p0, p1, sigma_px, st))
    return out


def sample_profiles(rel: np.ndarray, seg: Segment, half_width_px: float, step_px: float = 1.0, du_px: float = 0.5,
                    trim_px: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Perpendicular profiles along a segment: returns (u offsets px [U], along positions px [S], profiles [S, U])."""
    L = seg.length
    s = np.arange(trim_px, max(L - trim_px, trim_px + 1e-6), step_px)
    u = np.arange(-half_width_px, half_width_px + 1e-9, du_px)
    t, nrm = seg.direction, seg.normal
    P = seg.p0[None, None, :] + s[:, None, None] * t[None, None, :] + u[None, :, None] * nrm[None, None, :]
    prof = ndi.map_coordinates(rel, [P[..., 0].ravel(), P[..., 1].ravel()], order=1, mode="nearest").reshape(len(s), len(u))
    inside = (P[..., 0] >= 0) & (P[..., 0] <= rel.shape[0] - 1) & (P[..., 1] >= 0) & (P[..., 1] <= rel.shape[1] - 1)
    prof = np.where(inside, prof, np.nan)
    return u, s, prof


def align_profiles(u: np.ndarray, prof: np.ndarray, max_shift_px: float, iters: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Align each profile to the running mean by integer-sample cross-correlation (absorbs slight curvature and
    centreline error); returns (mean profile, per-profile shifts in samples)."""
    P = np.where(np.isnan(prof), np.nanmean(prof), prof)
    du = u[1] - u[0]
    U = P.shape[1]
    ms = max(1, int(round(max_shift_px / du)))
    shifts = np.zeros(len(P), int)
    ref = P.mean(0)
    P0 = P - P.mean(1, keepdims=True)
    FP = np.fft.rfft(P0, n=2 * U, axis=1)
    lags = np.r_[0:ms + 1, -ms:0]
    for _ in range(iters):
        r0 = ref - ref.mean()
        cc = np.fft.irfft(FP * np.conj(np.fft.rfft(r0, n=2 * U))[None, :], n=2 * U, axis=1)
        cand = cc[:, lags % (2 * U)]
        shifts = lags[np.argmax(cand, axis=1)]
        idx = (np.arange(U)[None, :] + shifts[:, None]) % U
        ref = np.take_along_axis(P, idx, 1).mean(0)
    return ref, shifts
