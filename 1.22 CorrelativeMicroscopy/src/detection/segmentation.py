"""Generic, unsupervised feature-detection algorithms (no ground-truth labels exist → no accuracy is claimed).

* ``robust_z``: background-flattened, robustly standardised contrast map.
* ``detect_blobs``: hysteresis thresholding of robust z, morphological clean-up, optional watershed splitting.
* ``gmm_classify``: Gaussian-mixture phase classification with per-pixel posterior probabilities.
* ``isolation_forest_scores``: multichannel unsupervised anomaly score on a binned grid.
* ``segmentation_stability``: re-run a detector under parameter perturbations and measure per-feature IoU.
All functions are deterministic (fixed seeds).
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, measure, morphology, segmentation
from skimage.feature import peak_local_max


def _remove_small(binary: np.ndarray, min_area_px: int) -> np.ndarray:
    lab, n = ndi.label(binary)
    if n == 0:
        return binary
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_area_px
    keep[0] = False
    return keep[lab]


def robust_z(img: np.ndarray, bg_px: float, smooth_px: float = 1.0, mask: Optional[np.ndarray] = None) -> np.ndarray:
    a = np.asarray(img, np.float64)
    fin = np.isfinite(a) if mask is None else (np.isfinite(a) & mask)
    f = np.where(fin, a, np.nanmedian(a[fin]))
    if smooth_px > 0:
        f = ndi.gaussian_filter(f, smooth_px)
    bg = ndi.gaussian_filter(f, bg_px) if bg_px > 0 else np.median(f[fin])
    r = f - bg
    v = r[fin]
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med)) + 1e-12
    z = (r - med) / mad
    z[~fin] = np.nan
    return z


def detect_blobs(img: np.ndarray, polarity: str, z_thr: float, bg_px: float, smooth_px: float, min_area_px: int,
                 split_min_distance_px: Optional[int] = None, mask: Optional[np.ndarray] = None,
                 max_area_frac: float = 0.25) -> tuple[np.ndarray, np.ndarray]:
    """Return (label image, z map). polarity: 'dark' | 'bright'."""
    z = robust_z(img, bg_px, smooth_px, mask)
    s = -z if polarity == "dark" else z
    s = np.nan_to_num(s, nan=0.0)
    binary = filters.apply_hysteresis_threshold(s, z_thr / 2.0, z_thr)
    binary = ndi.binary_opening(binary, structure=morphology.disk(1))
    binary = ndi.binary_fill_holes(binary)
    binary = _remove_small(binary, min_area_px)
    if mask is not None:
        binary &= mask
    if split_min_distance_px:
        dist = ndi.distance_transform_edt(binary)
        lab0, _ = ndi.label(binary)
        pk = peak_local_max(dist, min_distance=split_min_distance_px, labels=lab0, exclude_border=False)
        markers = np.zeros_like(lab0)
        markers[tuple(pk.T)] = np.arange(1, len(pk) + 1)
        lab = segmentation.watershed(-dist, markers, mask=binary)
    else:
        lab, _ = ndi.label(binary)
    # discard regions covering an implausibly large fraction (background leakage)
    if lab.max():
        sizes = np.bincount(lab.ravel())
        big = np.where(sizes > max_area_frac * lab.size)[0]
        for b in big:
            if b:
                lab[lab == b] = 0
    lab = measure.label(lab > 0) if not split_min_distance_px else segmentation.relabel_sequential(lab)[0]
    return lab.astype(np.int32), z


def gmm_classify(X: np.ndarray, n_components: int, seed: int = 0) -> dict:
    """GMM on rows of X (n_samples, n_features) with NaN rows skipped. Returns labels, posterior max, model params.

    Components are ordered by the mean of the first feature (deterministic naming)."""
    from sklearn.mixture import GaussianMixture
    ok = np.isfinite(X).all(1)
    g = GaussianMixture(n_components, covariance_type="full", random_state=seed, n_init=3).fit(X[ok])
    order = np.argsort(g.means_[:, 0])
    remap = np.empty_like(order)
    remap[order] = np.arange(n_components)
    post = np.full((X.shape[0], n_components), np.nan)
    post[ok] = g.predict_proba(X[ok])[:, order]
    lab = np.full(X.shape[0], -1)
    lab[ok] = np.argmax(post[ok], 1)
    return {"labels": lab, "posterior": post, "posterior_max": np.where(ok, np.max(np.nan_to_num(post, nan=-1), 1), np.nan),
            "means": g.means_[order].tolist(), "covariances": g.covariances_[order].tolist(),
            "weights": g.weights_[order].tolist(), "bic": float(g.bic(X[ok])),
            "bic_1": float(GaussianMixture(1, random_state=seed).fit(X[ok]).bic(X[ok]))}


def isolation_forest_scores(stack: list[np.ndarray], bin_px: int, seed: int = 0, contamination: float = 0.01) -> np.ndarray:
    """Anomaly score (higher = more anomalous) per pixel, computed on bin_px×bin_px block means, upsampled."""
    from sklearn.ensemble import IsolationForest
    H, W = stack[0].shape
    h, w = H // bin_px, W // bin_px
    feats = []
    for a in stack:
        a = np.asarray(a, float)[: h * bin_px, : w * bin_px]
        b = np.nanmean(a.reshape(h, bin_px, w, bin_px), axis=(1, 3))
        mu, sd = np.nanmedian(b), 1.4826 * np.nanmedian(np.abs(b - np.nanmedian(b))) + 1e-12
        feats.append((b - mu) / sd)
    X = np.stack([f.ravel() for f in feats], 1)
    ok = np.isfinite(X).all(1)
    score = np.full(X.shape[0], np.nan)
    if ok.sum() > 50:
        iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=seed).fit(X[ok])
        score[ok] = -iso.score_samples(X[ok])
    S = score.reshape(h, w)
    up = np.kron(np.nan_to_num(S, nan=np.nanmin(S) if np.isfinite(S).any() else 0), np.ones((bin_px, bin_px)))
    out = np.full((H, W), np.nan)
    out[: h * bin_px, : w * bin_px] = up
    return out


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def segmentation_stability(base_labels: np.ndarray, detector: Callable[..., np.ndarray], perturbations: list[dict]) -> dict:
    """For every base feature: mean best-IoU over perturbed segmentations, detection rate (IoU>0.5), area CV."""
    n = int(base_labels.max())
    props = measure.regionprops(base_labels)
    per = {p.label: {"ious": [], "areas": []} for p in props}
    for kw in perturbations:
        lab = detector(**kw)
        for p in props:
            r0, c0, r1, c1 = p.bbox
            pad = 5
            sl = (slice(max(r0 - pad, 0), r1 + pad), slice(max(c0 - pad, 0), c1 + pad))
            bm = base_labels[sl] == p.label
            cand = np.unique(lab[sl][bm])
            cand = cand[cand > 0]
            best, area = 0.0, 0
            for c in cand:
                pm = lab[sl] == c
                i = _iou(bm, pm)
                if i > best:
                    best, area = i, int((lab == c).sum())
            per[p.label]["ious"].append(best)
            per[p.label]["areas"].append(area if best > 0 else 0)
    out = {}
    for p in props:
        ious = np.array(per[p.label]["ious"])
        areas = np.array([a for a in per[p.label]["areas"] if a > 0] + [p.area])
        out[p.label] = {"stability_iou": float(ious.mean()) if len(ious) else float("nan"),
                        "detection_rate": float((ious > 0.5).mean()) if len(ious) else float("nan"),
                        "area_cv": float(areas.std() / areas.mean()) if len(areas) > 1 else float("nan"),
                        "n_perturbations": int(len(ious))}
    return out


def sparse_count_hotspots(img: np.ndarray, window_px: int = 9, alpha: float = 1e-3,
                          min_area_px: int = 4) -> tuple[np.ndarray, dict]:
    """Hot spots in a sparse event map (most pixels zero): events (pixels > 0) counted in a window and tested
    against a homogeneous Poisson rate estimated from the whole field; Bonferroni correction over independent
    windows (N_pixels / window²).  Returns (labels, stats)."""
    from scipy.stats import poisson
    a = np.asarray(img, float)
    fin = np.isfinite(a)
    ev = ((a > 0) & fin).astype(float)
    lam = ev[fin].mean()
    k = ndi.uniform_filter(ev, window_px) * window_px ** 2
    mu = lam * window_px ** 2
    n_windows = max(fin.sum() / window_px ** 2, 1)
    p_thr = alpha / n_windows
    k_thr = int(poisson.isf(p_thr, mu)) + 1
    sig = (k >= k_thr) & fin
    sig = _remove_small(sig, min_area_px)
    lab, n = ndi.label(sig)
    return lab.astype(np.int32), {"event_rate_per_px": float(lam), "expected_per_window": float(mu),
                                  "count_threshold": k_thr, "p_threshold": float(p_thr), "n_hotspots": int(n),
                                  "window_px": window_px}


DEFAULT_PERTURBATIONS = [
    {"z_scale": 0.8}, {"z_scale": 1.25}, {"smooth_scale": 0.7}, {"smooth_scale": 1.4},
    {"bg_scale": 0.7}, {"bg_scale": 1.4},
]
