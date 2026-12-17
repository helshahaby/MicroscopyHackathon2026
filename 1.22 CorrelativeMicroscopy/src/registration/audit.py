"""Registration audit: multi-method estimation, validation metrics, decision system and recovery.

This module is *additive*: it re-examines every material/modality pair used (or rejected) by the pipeline, with
independent methods, and classifies each pair as

  ACCEPTED                 — ≥2 independent method families agree within tolerance, strong similarity peak,
                             stable under preprocessing/initialisation changes, landmarks (if any) consistent;
  ACCEPTED_WITH_LIMITATIONS— a strong, stable solution exists but some evidence is missing or partly inconsistent
                             (e.g. no second method family, local distortion, few landmarks); usable only for the
                             analyses listed in ``allowed_uses`` with an inflated σ;
  REJECTED                 — no solution passes; recovery attempts are made (alternative preprocessing,
                             reference channels, ROI restriction, mutual-information search) before the pair is
                             classified as unresolved.  A rejected pair is never used for pixel-level comparison,
                             and missing alignment is never interpreted as conflicting evidence.

Method families (chosen per pair by image characteristics, not applied blindly):
  intensity   masked NCC on high-pass / gradient representations (Padfield), single scale
  multiscale  coarse (4× pixel) global search → fine local refinement
  feature     SIFT keypoints + ratio test + RANSAC similarity (only when both images have texture; skipped for
              coarse/featureless maps where keypoints are meaningless)
  landmark    independent blob centroids detected separately in each image and matched after alignment
  local       3×3 sub-field (ROI) registrations → affine fit to the shift field → non-rigid residual
  mi          normalised-mutual-information translation search (recovery for contrast-unrelated modalities),
              significance by comparison with the NMI distribution over the search grid
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Callable, Optional

import numpy as np
from scipy import ndimage as ndi

from ..ingestion.loaders import Channel, Sample
from ..ingestion.metadata import FrameGeometry
from .core import (_frame_on_pixel, masked_ncc, normalized_mutual_information, peak_statistics, preprocess,
                   register_translation, resample_to_frame)
from .plans import eds_total_counts_channel
from .workspace import downsample_channel

ACCEPT_Z = 8.0
REJECT_Z = 5.0


# ------------------------------------------------------------------------------------------------ helpers
def _images(ref: Channel, mov: Channel, px: float, rep: str, hp: float, mov_scale: float = 1.0,
            ref_mask_fn: Optional[Callable] = None):
    ref_g, ref_shape = _frame_on_pixel(ref.geometry, px)
    mg = mov.geometry
    if mov_scale != 1.0:
        cx, cy = 0.5 * (mg.x_start + mg.x_end), 0.5 * (mg.y_start + mg.y_end)
        mg = FrameGeometry(cx + (mg.x_start - cx) * mov_scale, cx + (mg.x_end - cx) * mov_scale,
                           cy + (mg.y_start - cy) * mov_scale, cy + (mg.y_end - cy) * mov_scale, mg.nx, mg.ny)
    mov_g, mov_shape = _frame_on_pixel(mg, px)
    ri = resample_to_frame(ref.data, ref.geometry, ref_g, ref_shape)
    if ref_mask_fn is not None:
        ri = np.where(ref_mask_fn(ri), ri, np.nan)
    mi = resample_to_frame(mov.data, mg, mov_g, mov_shape)
    fr, fm = preprocess(ri, rep, px, hp)
    mr, mm = preprocess(mi, rep, px, hp)
    return ref_g, mov_g, ri, mi, fr, fm, mr, mm


def _offset_from_disp(ref_g, mov_g, px, dy, dx):
    return ((mov_g.x_start - ref_g.x_start) - dx * px, (mov_g.y_start - ref_g.y_start) - dy * px)


def _dist(a, b) -> float:
    if a is None or b is None:
        return float("nan")
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


@dataclass
class MethodResult:
    method: str
    family: str
    status: str                        # ok | failed | skipped
    offset_um: Optional[tuple] = None
    scale: Optional[float] = None
    rotation_deg: Optional[float] = None
    metrics: dict = field(default_factory=dict)
    note: str = ""


@dataclass
class PairAudit:
    material: str
    pair: str
    reference: str
    moving: str
    image_characteristics: dict
    methods: list = field(default_factory=list)
    consensus_offset_um: Optional[tuple] = None
    consensus_sigma_um: Optional[float] = None
    tolerance_um: Optional[float] = None
    agreement: dict = field(default_factory=dict)
    landmark: dict = field(default_factory=dict)
    local_distortion: dict = field(default_factory=dict)
    sensitivity: dict = field(default_factory=dict)
    overlap: dict = field(default_factory=dict)
    decision: str = "REJECTED"
    allowed_uses: list = field(default_factory=list)
    reasons: list = field(default_factory=list)
    recovery_attempts: list = field(default_factory=list)
    recommended_recovery_action: str = ""
    pipeline_result: dict = field(default_factory=dict)
    pipeline_consistency: str = ""

    def to_dict(self):
        d = asdict(self)
        d["methods"] = [asdict(m) if not isinstance(m, dict) else m for m in self.methods]
        return d


# ------------------------------------------------------------------------------------------------ methods
def m_intensity(ref, mov, px, rep, hp, mov_scale=1.0, search=None, prior=(0.0, 0.0), polarity="auto", name="intensity"):
    r = register_translation(ref, mov, representation=rep, work_pixel_um=px, highpass_um=hp, mov_scale=mov_scale,
                             search_um=search, prior_offset_um=prior, n_boot=0, polarity=polarity)
    st = "ok" if np.isfinite(r.peak_z) and r.peak_z >= REJECT_Z else "failed"
    return MethodResult(name, "intensity", st, r.world_offset_um if st == "ok" else None, mov_scale, 0.0,
                        {"peak_ncc": r.peak_ncc, "peak_z": r.peak_z, "peak_ratio": r.peak_ratio,
                         "nmi_registered": r.nmi_registered, "nmi_stage": r.nmi_stage, "polarity": r.notes[0] if r.notes else ""},
                        "" if st == "ok" else f"weak NCC peak (z={r.peak_z:.1f} < {REJECT_Z})"), r


def m_multiscale(ref, mov, px, rep, hp, mov_scale=1.0, search=None):
    coarse_px = px * 4
    rc = register_translation(ref, mov, representation=rep, work_pixel_um=coarse_px, highpass_um=max(hp, 4 * coarse_px),
                              mov_scale=mov_scale, search_um=search, n_boot=0)
    if not (np.isfinite(rc.peak_z) and rc.peak_z >= REJECT_Z):
        return MethodResult("multiscale (coarse 4× → fine)", "multiscale", "failed", None, mov_scale, 0.0,
                            {"coarse_z": rc.peak_z}, "coarse level has no significant peak")
    # fine level: local search ±3 coarse pixels around the coarse solution (prior expressed relative to stage)
    rf = register_translation(ref, mov, representation=rep, work_pixel_um=px, highpass_um=hp, mov_scale=mov_scale,
                              search_um=3 * coarse_px, prior_offset_um=(rc.world_offset_um[0], rc.world_offset_um[1]),
                              n_boot=0)
    # significance is established by the coarse *global* search; a robust z over the small refinement window is not
    # meaningful, so refinement is accepted when it stays within 1.5 coarse pixels of the coarse solution.
    shift = _dist(rf.world_offset_um, rc.world_offset_um)
    st = "ok" if np.isfinite(rf.peak_ncc) and shift <= 1.5 * coarse_px else "failed"
    return MethodResult("multiscale (coarse 4× → fine)", "multiscale", st, rf.world_offset_um if st == "ok" else None,
                        mov_scale, 0.0, {"coarse_offset_um": rc.world_offset_um, "coarse_z": rc.peak_z,
                                         "fine_ncc": rf.peak_ncc, "refinement_shift_um": shift},
                        "" if st == "ok" else "fine refinement left the coarse basin")


def m_feature(ref, mov, px, rep, hp, mov_scale=1.0, min_inliers=12):
    import cv2
    ref_g, mov_g, ri, mi, fr, fm, mr, mm = _images(ref, mov, px, rep, hp, mov_scale)
    if min(fr.shape) < 120 or min(mr.shape) < 120:
        return MethodResult("SIFT + RANSAC similarity", "feature", "skipped",
                            note="image too small at working resolution for meaningful keypoints")
    to8 = lambda a, m: np.where(m, np.clip((a + 6) / 12 * 255, 0, 255), 0).astype(np.uint8)
    sift = cv2.SIFT_create(nfeatures=4000)
    k1, d1 = sift.detectAndCompute(to8(fr, fm), (fm * 255).astype(np.uint8))
    k2, d2 = sift.detectAndCompute(to8(mr, mm), (mm * 255).astype(np.uint8))
    if d1 is None or d2 is None or len(k1) < min_inliers or len(k2) < min_inliers:
        return MethodResult("SIFT + RANSAC similarity", "feature", "failed", note="too few keypoints")
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d2, d1, k=2)
    good = [a for a, b in (m for m in matches if len(m) == 2) if a.distance < 0.75 * b.distance]
    if len(good) < min_inliers:
        return MethodResult("SIFT + RANSAC similarity", "feature", "failed", metrics={"ratio_test_matches": len(good)},
                            note="too few ratio-test matches (modalities may not share keypoint structure)")
    src = np.float32([k2[m.queryIdx].pt for m in good])   # moving (x, y)
    dst = np.float32([k1[m.trainIdx].pt for m in good])   # reference
    A, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0, maxIters=5000,
                                         confidence=0.999, refineIters=10)
    if A is None or inl is None or inl.sum() < min_inliers:
        return MethodResult("SIFT + RANSAC similarity", "feature", "failed",
                            metrics={"ratio_test_matches": len(good), "inliers": int(0 if inl is None else inl.sum())},
                            note="RANSAC found no consistent similarity transform")
    inl = inl.ravel().astype(bool)
    s = float(np.hypot(A[0, 0], A[1, 0]))
    rot = float(np.degrees(np.arctan2(A[1, 0], A[0, 0])))
    proj = (A[:, :2] @ src[inl].T).T + A[:, 2]
    resid = float(np.sqrt(np.mean(np.sum((proj - dst[inl]) ** 2, 1)))) * px
    c = np.array([mr.shape[1] / 2, mr.shape[0] / 2])
    cr = A[:, :2] @ c + A[:, 2]
    off = ((mov_g.x_start + c[0] * px) - (ref_g.x_start + cr[0] * px), (mov_g.y_start + c[1] * px) - (ref_g.y_start + cr[1] * px))
    return MethodResult("SIFT + RANSAC similarity", "feature", "ok", off, s * mov_scale, rot,
                        {"ratio_test_matches": len(good), "inliers": int(inl.sum()), "inlier_fraction": float(inl.mean()),
                         "reprojection_rms_um": resid, "scale_relative_to_metadata": s, "rotation_deg": rot})


def landmark_check(ref, mov, offset, px, mov_scale=1.0, radius_um=0.8, smooth_um=None, max_n=60) -> dict:
    """Independent landmarks: local-contrast blobs detected separately in each image, matched after applying the
    candidate offset.  Returns match count, mean residual (should be ≈0) and RMS residual."""
    from skimage.feature import peak_local_max
    from .core import translation_matrix
    ref_g, ref_shape = _frame_on_pixel(ref.geometry, px)
    ri = resample_to_frame(ref.data, ref.geometry, ref_g, ref_shape)
    mg = mov.geometry
    if mov_scale != 1.0:
        cx, cy = 0.5 * (mg.x_start + mg.x_end), 0.5 * (mg.y_start + mg.y_end)
        mg = FrameGeometry(cx + (mg.x_start - cx) * mov_scale, cx + (mg.x_end - cx) * mov_scale,
                           cy + (mg.y_start - cy) * mov_scale, cy + (mg.y_end - cy) * mov_scale, mg.nx, mg.ny)
    mi = resample_to_frame(mov.data, mg, ref_g, ref_shape, transform=translation_matrix(*offset))
    smooth_um = smooth_um or 2.0 * px
    radius_um = max(radius_um, 3 * px)
    common = np.isfinite(ri) & np.isfinite(mi)
    if common.mean() < 0.05:
        return {"status": "insufficient overlap"}

    def pts(a):
        f = np.where(np.isfinite(a), a, np.nanmedian(a))
        b = ndi.gaussian_filter(f, smooth_um / px) - ndi.gaussian_filter(f, 6 * smooth_um / px)
        b = np.abs(b) / (np.nanstd(b[common]) + 1e-12)
        b[~ndi.binary_erosion(common, iterations=5)] = 0
        return peak_local_max(b, min_distance=max(int(radius_um / px), 2), threshold_abs=2.0, num_peaks=max_n)
    p1, p2 = pts(ri), pts(mi)
    if len(p1) < 3 or len(p2) < 3:
        return {"status": "too few distinctive landmarks", "n_ref": int(len(p1)), "n_mov": int(len(p2))}
    from scipy.spatial import cKDTree
    d, j = cKDTree(p2).query(p1, distance_upper_bound=radius_um / px)
    ok = np.isfinite(d)
    if ok.sum() < 3:
        return {"status": "landmarks do not correspond", "n_ref": int(len(p1)), "n_mov": int(len(p2)), "n_matched": int(ok.sum())}
    vec = (p2[j[ok]] - p1[ok]) * px          # (row, col) residuals in µm
    # chance level: matches expected for randomly placed points at this density
    dens = len(p2) / common.sum()
    chance = len(p1) * dens * np.pi * (radius_um / px) ** 2
    return {"status": "ok", "n_ref": int(len(p1)), "n_mov": int(len(p2)), "n_matched": int(ok.sum()),
            "expected_matches_by_chance": float(chance),
            "mean_residual_um": [float(vec[:, 1].mean()), float(vec[:, 0].mean())],
            "rms_residual_um": float(np.sqrt(np.mean(np.sum(vec ** 2, 1)))),
            "match_significant": bool(ok.sum() > max(3, 3 * chance))}


def local_shift_field(ref, mov, offset, px, rep, hp, mov_scale=1.0, grid=3, search_um=2.0) -> dict:
    """ROI-based registration of grid×grid sub-fields of the moving image around the candidate; affine fit → residual."""
    ref_g, mov_g, ri, mi, fr, fm, mr, mm = _images(ref, mov, px, rep, hp, mov_scale)
    H, W = mr.shape
    ph, pw = int(H / grid * 1.3), int(W / grid * 1.3)
    dx0 = (mov_g.x_start - offset[0] - ref_g.x_start) / px
    dy0 = (mov_g.y_start - offset[1] - ref_g.y_start) / px
    win = search_um / px
    rows = []
    for sy in np.linspace(0, H - ph, grid).astype(int):
        for sx in np.linspace(0, W - pw, grid).astype(int):
            sub, sm = mr[sy:sy + ph, sx:sx + pw], mm[sy:sy + ph, sx:sx + pw]
            if sm.mean() < 0.5:
                continue
            c, N, org = masked_ncc(fr, fm, sub, sm, min_overlap=int(0.5 * sm.sum()))
            kk, ll = np.indices(c.shape)
            c = np.where((np.abs(kk - org[0] - (dy0 + sy)) <= win) & (np.abs(ll - org[1] - (dx0 + sx)) <= win), c, np.nan)
            st = peak_statistics(np.abs(c) if np.nanmax(np.abs(c)) == np.nanmax(-c) else c)
            if st.get("ok") and st["peak"] > 0.15 and st["z"] > 4:
                ddx = (st["sub_l"] - org[1] - sx - dx0) * px
                ddy = (st["sub_k"] - org[0] - sy - dy0) * px
                rows.append((mov_g.x_start + (sx + pw / 2) * px, mov_g.y_start + (sy + ph / 2) * px, -ddx, -ddy, st["peak"]))
    if len(rows) < 4:
        return {"status": "too few sub-fields with a significant peak", "n_subfields": len(rows)}
    R = np.array(rows)
    X = np.stack([R[:, 0] - R[:, 0].mean(), R[:, 1] - R[:, 1].mean(), np.ones(len(R))], 1)
    cx, *_ = np.linalg.lstsq(X, R[:, 2], rcond=None)
    cy, *_ = np.linalg.lstsq(X, R[:, 3], rcond=None)
    res = np.hypot(R[:, 2] - X @ cx, R[:, 3] - X @ cy)
    return {"status": "ok", "n_subfields": int(len(R)),
            "shift_um": R[:, 2:4].tolist(), "subfield_centres_um": R[:, :2].tolist(),
            "translation_spread_um": float(np.hypot(R[:, 2].std(), R[:, 3].std())),
            "affine_linear_terms": {"dxdx": float(cx[0]), "dxdy": float(cx[1]), "dydx": float(cy[0]), "dydy": float(cy[1])},
            "implied_scale_error": float(0.5 * (cx[0] + cy[1])), "implied_rotation_rad": float(0.5 * (cy[0] - cx[1])),
            "nonrigid_residual_rms_um": float(np.sqrt(np.mean(res ** 2))), "max_residual_um": float(res.max())}


def m_mutual_information(ref, mov, px, center_offset, search_um, step_um=None) -> MethodResult:
    """NMI translation search on raw intensities (recovery for modalities whose contrasts are not linearly related)."""
    from .core import translation_matrix
    step_um = step_um or px
    ref_g, ref_shape = _frame_on_pixel(ref.geometry, px)
    ri = resample_to_frame(ref.data, ref.geometry, ref_g, ref_shape)
    grid = np.arange(-search_um, search_um + 1e-9, step_um)
    S = np.full((len(grid), len(grid)), np.nan)
    for i, oy in enumerate(grid):
        for j, ox in enumerate(grid):
            mi = resample_to_frame(mov.data, mov.geometry, ref_g, ref_shape,
                                   transform=translation_matrix(center_offset[0] + ox, center_offset[1] + oy))
            if (np.isfinite(mi) & np.isfinite(ri)).mean() > 0.1:
                S[i, j] = normalized_mutual_information(ri, mi, bins=24)
    if not np.isfinite(S).any():
        return MethodResult("NMI translation search", "mi", "failed", note="no overlap")
    i, j = np.unravel_index(np.nanargmax(S), S.shape)
    v = S[np.isfinite(S)]
    z = (S[i, j] - np.median(v)) / (1.4826 * np.median(np.abs(v - np.median(v))) + 1e-12)
    st = "ok" if z >= ACCEPT_Z else "failed"
    off = (center_offset[0] + grid[j], center_offset[1] + grid[i])
    edge = i in (0, len(grid) - 1) or j in (0, len(grid) - 1)
    return MethodResult("NMI translation search", "mi", st if not edge else "failed", off if st == "ok" and not edge else None,
                        1.0, 0.0, {"nmi_peak": float(S[i, j]), "nmi_z": float(z), "peak_on_search_edge": bool(edge),
                                   "grid_step_um": step_um, "search_um": search_um},
                        "" if st == "ok" and not edge else "NMI surface has no significant interior maximum")


# ------------------------------------------------------------------------------------------------ audit of one pair
def audit_pair(material: str, pair: str, ref: Channel, mov: Channel, *, px: float, rep: str = "highpass", hp: float = 1.5,
               mov_scale: float = 1.0, search: Optional[float] = None, use_feature: bool = True,
               recovery_refs: Optional[list] = None, pipeline_result: Optional[dict] = None,
               by_construction: bool = False) -> PairAudit:
    chars = {"ref_pixel_um": abs(ref.geometry.pixel_x_um), "mov_pixel_um": abs(mov.geometry.pixel_x_um),
             "ref_fov_um": [ref.geometry.width_um, ref.geometry.height_um],
             "mov_fov_um": [mov.geometry.width_um, mov.geometry.height_um], "working_pixel_um": px,
             "representation": rep, "highpass_um": hp, "metadata_scale_factor": mov_scale,
             "pixel_ratio": abs(mov.geometry.pixel_x_um / ref.geometry.pixel_x_um)}
    A = PairAudit(material, pair, ref.key, mov.key, chars, pipeline_result=pipeline_result or {})
    m1, r1 = m_intensity(ref, mov, px, rep, hp, mov_scale, search)
    A.methods.append(m1)
    A.methods.append(m_multiscale(ref, mov, px, rep, hp, mov_scale, search))
    coarse = chars["mov_pixel_um"] > 4 * chars["ref_pixel_um"] or min(mov.data.shape) < 200
    if use_feature and not coarse:
        A.methods.append(m_feature(ref, mov, px, rep, hp, mov_scale))
    else:
        A.methods.append(MethodResult("SIFT + RANSAC similarity", "feature", "skipped",
                                      note="moving image is a coarse map (EDS-like sampling); keypoint matching not meaningful"))
    ok = [m for m in A.methods if m.status == "ok"]
    # sensitivity to preprocessing and initialisation (intensity family)
    sens = []
    if m1.status == "ok":
        for hp2 in (0.5 * hp, 2 * hp):
            mm_, _ = m_intensity(ref, mov, px, rep, hp2, mov_scale, search, name=f"intensity hp={hp2:g}")
            sens.append({"variant": f"highpass {hp2:g} µm", "offset_um": mm_.offset_um, "z": mm_.metrics.get("peak_z")})
        alt = "gradmag" if rep == "highpass" else "highpass"
        mm_, _ = m_intensity(ref, mov, px, alt, hp, mov_scale, search, name=f"intensity {alt}")
        sens.append({"variant": f"representation {alt}", "offset_um": mm_.offset_um, "z": mm_.metrics.get("peak_z")})
        s0 = search if search else 3.0
        for dxy in ((1.0, 1.0), (-1.0, -1.0)):
            # convergence test: local search started 1.4 µm away; graded by where it converges (interior peak),
            # not by a robust z over the small window (which is not meaningful for local searches)
            prior = (m1.offset_um[0] + dxy[0], m1.offset_um[1] + dxy[1])
            sw = max(s0, 2.5)
            rr = register_translation(ref, mov, representation=rep, work_pixel_um=px, highpass_um=hp, mov_scale=mov_scale,
                                      search_um=sw, prior_offset_um=prior, n_boot=0)
            interior = np.isfinite(rr.peak_ncc) and max(abs(rr.world_offset_um[0] - prior[0]), abs(rr.world_offset_um[1] - prior[1])) < sw - 2 * px
            sens.append({"variant": f"initialisation offset {dxy} µm", "offset_um": rr.world_offset_um if interior else None,
                         "z": rr.peak_z, "note": "converged to interior peak" if interior else "peak on search edge"})
        d = [_dist(s["offset_um"], m1.offset_um) for s in sens if s["offset_um"] is not None]
        rep_dev = [_dist(s["offset_um"], m1.offset_um) for s in sens if s["variant"].startswith("representation") and s["offset_um"]]
        A.sensitivity = {"variants": sens, "max_deviation_um": float(max(d)) if d else None,
                         "representation_dependence_um": float(max(rep_dev)) if rep_dev else None,
                         "n_variants_failed": int(sum(s["offset_um"] is None for s in sens))}
    # consensus + tolerance
    if ok:
        offs = np.array([m.offset_um for m in ok])
        A.consensus_offset_um = tuple(np.median(offs, 0).tolist())
        # tolerance = 3σ of the independent ROI (sub-field) estimate, floored at 2 working pixels / half a native pixel
        A.local_distortion = local_shift_field(ref, mov, A.consensus_offset_um, px, rep, hp, mov_scale)
        sig_loc = (np.hypot(A.local_distortion["translation_spread_um"], px / 2)
                   if A.local_distortion.get("status") == "ok" else px)
        tol = max(3 * sig_loc, 2 * px, 0.5 * chars["mov_pixel_um"])
        A.tolerance_um = float(tol)
        fams = {m.family: m for m in ok}
        pd_ = {f"{a}↔{b}": _dist(fams[a].offset_um, fams[b].offset_um) for i, a in enumerate(fams) for b in list(fams)[i + 1:]}
        A.agreement = {"families_ok": list(fams), "pairwise_distance_um": pd_,
                       "families_agreeing_with_intensity": [f for f, m in fams.items() if _dist(m.offset_um, m1.offset_um) <= tol]
                       if m1.status == "ok" else []}
        A.landmark = landmark_check(ref, mov, A.consensus_offset_um, px, mov_scale)
        spread = [v for v in pd_.values() if np.isfinite(v)]
        comps = [px / 2, *(spread or [0.0])]
        if A.local_distortion.get("status") == "ok":
            comps.append(A.local_distortion["nonrigid_residual_rms_um"])
        if A.sensitivity.get("max_deviation_um") is not None:
            comps.append(A.sensitivity["max_deviation_um"] / 2)
        A.consensus_sigma_um = float(np.sqrt(np.sum(np.square(comps)) / max(len(comps) - 1, 1)))
        ov = r1.overlap_px * px ** 2 if r1 is not None else 0
        A.overlap = {"overlap_area_um2": float(ov),
                     "fraction_of_moving_fov": float(ov / (chars["mov_fov_um"][0] * chars["mov_fov_um"][1] * mov_scale ** 2))}
    _decide(A, m1, by_construction)
    # recovery for rejected pairs
    if A.decision == "REJECTED":
        _recover(A, ref, mov, px, hp, mov_scale, search, recovery_refs or [])
    _pipeline_consistency(A)
    return A


def _decide(A: PairAudit, m1: MethodResult, by_construction: bool):
    ok = [m for m in A.methods if m.status == "ok"]
    tol = A.tolerance_um or 0.0
    reasons = []
    strong = m1.status == "ok" and m1.metrics.get("peak_z", 0) >= ACCEPT_Z
    agree = [f for f in A.agreement.get("families_agreeing_with_intensity", []) if f != "intensity"]
    stable = A.sensitivity.get("max_deviation_um") is not None and A.sensitivity["max_deviation_um"] <= 2 * tol \
        and A.sensitivity.get("n_variants_failed", 9) <= 1
    lm = A.landmark
    lm_ok = lm.get("status") == "ok" and lm.get("match_significant") and lm.get("rms_residual_um", 9e9) <= max(3 * tol, 0.5) \
        and np.hypot(*lm.get("mean_residual_um", [9e9, 9e9])) <= max(2 * tol, 0.3)
    lm_bad = lm.get("status") == "ok" and lm.get("match_significant") and not lm_ok
    distort = A.local_distortion.get("status") == "ok" and A.local_distortion["nonrigid_residual_rms_um"] > 3 * tol
    if not ok:
        reasons.append("no method produced a significant, consistent solution")
    if m1.status == "ok" and not strong:
        reasons.append(f"intensity peak only moderately significant (z = {m1.metrics.get('peak_z', 0):.1f} < {ACCEPT_Z})")
    if strong and not agree:
        reasons.append("no second independent method family agrees within tolerance")
    if strong and not stable:
        reasons.append("solution not stable under preprocessing/initialisation changes")
    if lm_bad:
        reasons.append(f"independent landmarks inconsistent (RMS {lm['rms_residual_um']:.2f} µm)")
    if distort:
        reasons.append(f"local non-rigid residual {A.local_distortion['nonrigid_residual_rms_um']:.2f} µm exceeds 3× tolerance")
    if strong and agree and stable and not lm_bad and not distort and (lm_ok or len(agree) >= 2):
        A.decision = "ACCEPTED"
        A.allowed_uses = ["pixel-level cross-modal comparison", "feature-level statistics", "overlays"]
    elif strong and stable and not lm_bad:
        A.decision = "ACCEPTED_WITH_LIMITATIONS"
        if not lm_ok and "feature" not in agree:
            reasons.append("no confirmation by a similarity-independent family (feature matching failed/skipped and "
                           "landmarks not significant); multiscale agreement shares the NCC similarity measure")
        A.allowed_uses = ["feature-level statistics for features larger than ~4σ", "overlays (visual)",
                          "pixel-level comparison only with σ-propagation and sensitivity analysis"]
    elif m1.status == "ok" and m1.metrics.get("peak_z", 0) >= REJECT_Z and agree and not lm_bad:
        A.decision = "ACCEPTED_WITH_LIMITATIONS"
        A.allowed_uses = ["feature-level statistics for large features", "overlays (visual)"]
        reasons.append("accepted only because an independent method family agrees")
    else:
        A.decision = "REJECTED"
        A.allowed_uses = ["field-level statements at stage-coordinate precision only"]
    if by_construction and A.decision != "REJECTED":
        reasons.append("pair shares one acquisition frame; audit confirms no residual offset" if A.consensus_offset_um
                       and np.hypot(*A.consensus_offset_um) <= max(tol, 0.1) else
                       "pair shares one acquisition frame but a residual offset was measured")
    A.reasons = reasons


def _recover(A: PairAudit, ref, mov, px, hp, mov_scale, search, recovery_refs):
    attempts = []
    s_ = search if search else 8.0
    # 1. alternative preprocessing / polarity
    for rep in ("gradmag", "raw", "highpass"):
        for hp2 in (hp, 3 * hp):
            mm, _ = m_intensity(ref, mov, px * 2, rep, hp2, mov_scale, s_, name=f"recovery: {rep} hp={hp2:g} (2× coarser)")
            attempts.append({"attempt": mm.method, "status": mm.status, "offset_um": mm.offset_um, "z": mm.metrics.get("peak_z")})
    # 2. alternative reference channels
    for rc in recovery_refs:
        mm, _ = m_intensity(rc, mov, px * 2, "highpass", hp, mov_scale, s_, name=f"recovery: reference {rc.key}")
        attempts.append({"attempt": mm.method, "status": mm.status, "offset_um": mm.offset_um, "z": mm.metrics.get("peak_z")})
    # 3. ROI restriction to the most structured quadrant of the reference
    def roi_mask_fn(img):
        h, w = img.shape
        best, bm = -1, None
        for (y0, x0) in ((0, 0), (0, w // 2), (h // 2, 0), (h // 2, w // 2)):
            blk = img[y0:y0 + h // 2, x0:x0 + w // 2]
            v = np.nanstd(blk - ndi.gaussian_filter(np.nan_to_num(blk, nan=np.nanmean(blk)), 3))
            if v > best:
                best, bm = v, (y0, x0)
        m = np.zeros_like(img, bool)
        m[bm[0]:bm[0] + h // 2, bm[1]:bm[1] + w // 2] = True
        return m
    roi_ref = Channel(ref.key + "_roi", ref.data, ref.geometry, ref.units, ref.modality, ref.source)
    try:
        ref_g, ref_shape = _frame_on_pixel(ref.geometry, abs(ref.geometry.pixel_x_um))
        mask = roi_mask_fn(np.asarray(ref.data, float))
        roi_data = np.where(mask, np.asarray(ref.data, float), np.nan).astype(np.float32)
        roi_ref = Channel(ref.key + "_roi", roi_data, ref.geometry, ref.units, ref.modality, ref.source)
        mm, _ = m_intensity(roi_ref, mov, px * 2, "highpass", hp, mov_scale, s_, name="recovery: most-structured ROI of reference")
        attempts.append({"attempt": mm.method, "status": mm.status, "offset_um": mm.offset_um, "z": mm.metrics.get("peak_z")})
    except Exception as e:
        attempts.append({"attempt": "recovery: ROI", "status": "failed", "note": str(e)})
    # 4. mutual information search around the stage position
    mi = m_mutual_information(ref, mov, max(px * 2, 0.2), (0.0, 0.0), min(s_, 6.0), step_um=max(px * 2, 0.25))
    attempts.append({"attempt": mi.method, "status": mi.status, "offset_um": mi.offset_um, **mi.metrics})
    A.recovery_attempts = attempts
    okk = [a for a in attempts if a["status"] == "ok" and a.get("offset_um") is not None]
    # a recovered solution needs two independent attempts agreeing (one is not enough to trust)
    def fam(name):   # preprocessing variants of NCC are ONE family; reference change, ROI and MI are others
        if name.startswith("NMI"):
            return "mi"
        if "reference" in name:
            return "alt-reference"
        if "ROI" in name:
            return "roi"
        return "intensity-variant"
    agree_pairs = [(a, b) for i, a in enumerate(okk) for b in okk[i + 1:] if _dist(a["offset_um"], b["offset_um"]) <= max(4 * px, 0.5)
                   and fam(a["attempt"]) != fam(b["attempt"])] if okk else []
    if agree_pairs:
        a, b = agree_pairs[0]
        A.decision = "ACCEPTED_WITH_LIMITATIONS"
        A.consensus_offset_um = tuple(np.mean([a["offset_um"], b["offset_um"]], 0).tolist())
        A.allowed_uses = ["feature-level statistics for large features (recovered registration)"]
        A.reasons.append(f"recovered: '{a['attempt']}' and '{b['attempt']}' agree")
    else:
        A.reasons.append("all recovery attempts failed or disagree → unresolved")
        A.recommended_recovery_action = _recovery_advice(A)


def _recovery_advice(A: PairAudit) -> str:
    p = A.pair.lower()
    if "eds" in p and "polymer" in A.material:
        return ("EDS of PS/LDPE carries no domain contrast (Si substrate dominates, both polymers C/H). Image registration is "
                "not physically possible; acquire SE and EDS in one session with shared fiducial marks (e.g. FIB/indent "
                "markers) or record an EDS-compatible landmark (substrate edge) in both fields.")
    if "15kv" in p:
        return ("SE contrast changes with beam energy (interaction volume / charging); register via the BSD frame acquired "
                "with each SE image or re-acquire both energies in one scan with frame interleaving.")
    if "overview700" in p:
        return ("Overview SE and EDS maps share nominal coordinates within one experiment; pixel-level alignment cannot be "
                "verified at 0.7 µm sampling because the SE shows little structure inside the wire. Use field-level "
                "region statistics only, or acquire the SE simultaneously with the EDS map (same scan).")
    return "Acquire both modalities with shared fiducials or a common, structured reference channel."


def _pipeline_consistency(A: PairAudit):
    pr = A.pipeline_result
    if not pr:
        A.pipeline_consistency = "pair not used by the pipeline"
        return
    st = pr.get("status")
    off = pr.get("world_offset_um")
    d = _dist(off, A.consensus_offset_um) if off and A.consensus_offset_um else float("nan")
    if A.decision == "REJECTED" and st == "failed":
        A.pipeline_consistency = "consistent: pipeline and audit both reject this pair (not used for pixel-level analysis)"
    elif A.decision == "REJECTED" and st != "failed":
        A.pipeline_consistency = (f"WARNING: pipeline status '{st}' but audit REJECTS — downstream results using this pair "
                                  "must be treated as conditional")
    elif A.decision != "REJECTED" and st == "failed":
        A.pipeline_consistency = (f"pipeline marked 'failed'; audit recovered a solution ({A.decision}). Pipeline outputs were "
                                  "NOT changed; recovered transform is reported here for future use.")
    elif np.isfinite(d):
        A.pipeline_consistency = (f"consistent: pipeline offset differs from audit consensus by {d:.3f} µm "
                                  f"(tolerance {A.tolerance_um:.3f} µm)" if d <= max(2 * (A.tolerance_um or 0), 0.1) else
                                  f"DISCREPANCY: pipeline offset differs from audit consensus by {d:.3f} µm")
    else:
        A.pipeline_consistency = f"pipeline status '{st}', audit decision {A.decision}"


# ------------------------------------------------------------------------------------------------ per-material plans
def _pr(R: dict, key: str) -> dict:
    return (R or {}).get("results", {}).get(key, {})


def audit_material(sample: Sample, pipeline_registration: Optional[dict] = None, fast: bool = False) -> list[PairAudit]:
    R = pipeline_registration or {}
    out = []
    if sample.material == "brass":
        f = sample.fields["main"]
        se, sfs, afm, afmr, comp = f.get("se"), f.get("bsd_sfs_height"), f.get("afm_trace"), f.get("afm_retrace"), f.get("bsd_composition")
        bsum = Channel("bsd_sum", sum(np.asarray(f.get(f"bsd_{q}").data, float) for q in ("NE", "NW", "SE", "SW")).astype(np.float32),
                       se.geometry, "a.u.", "BSD", "sum")
        s = _pr(R, "afm_trace->sem_frame").get("scale", 1.0) or 1.0
        out.append(audit_pair("brass", "SE ↔ BSD sum (same frame)", se, bsum, px=0.0558, hp=1.0, search=4.0, by_construction=True))
        out.append(audit_pair("brass", "AFM trace → SEM frame (ref: BSD SfS height)", sfs, afm, px=0.0558, hp=1.0, mov_scale=s,
                              pipeline_result=_pr(R, "afm_trace->sem_frame"), recovery_refs=[se, comp]))
        out.append(audit_pair("brass", "AFM trace → SEM frame (ref: SE, independent)", se, afm, px=0.0558, hp=1.0, mov_scale=s))
        out.append(audit_pair("brass", "AFM retrace → SEM frame", sfs, afmr, px=0.0558, hp=1.0, mov_scale=s,
                              pipeline_result=_pr(R, "afm_retrace->sem_frame")))
        tot = eds_total_counts_channel(f)
        out.append(audit_pair("brass", "EDS (total counts) → SEM frame", comp, tot, px=0.2245, hp=4.0, search=6.0,
                              pipeline_result=_pr(R, "eds->sem_frame"), recovery_refs=[se, sfs]))
    elif sample.material == "polymer":
        for fn in ("fine", "broad"):
            f = sample.fields[fn]
            se, sfs, comp, afm = f.get("se"), f.get("bsd_sfs_height"), f.get("bsd_composition"), f.get("afm_trace")
            bsum = Channel("bsd_sum", sum(np.asarray(f.get(f"bsd_{q}").data, float) for q in ("NE", "NW", "SE", "SW")).astype(np.float32),
                           se.geometry, "a.u.", "BSD", "sum")
            out.append(audit_pair("polymer", f"{fn}: SE ↔ BSD sum (same frame)", se, bsum, px=0.06, hp=1.5, search=4.0, by_construction=True))
            out.append(audit_pair("polymer", f"{fn}: AFM → SEM frame", sfs, afm, px=0.06, hp=1.5, search=8.0,
                                  pipeline_result=_pr(R, f"{fn}:afm_trace->sem_frame"), recovery_refs=[comp, se]))
            if fn == "fine":
                out.append(audit_pair("polymer", "fine: FIRE topography → AFM frame", afm, f.get("fire_topography"), px=0.0441, hp=1.5,
                                      search=6.0, pipeline_result=_pr(R, "fine:fire_topography->afm_frame")))
                out.append(audit_pair("polymer", "fine: SE 15 kV → SE 7.5 kV", se, f.get("se_15kV"), px=0.04, hp=1.5, search=3.0,
                                      pipeline_result=_pr(R, "fine:se_15kV->se"), recovery_refs=[comp, bsum]))
                tot = eds_total_counts_channel(f)
                out.append(audit_pair("polymer", "fine: EDS (total counts) → SEM frame", comp, tot, px=0.2222, hp=4.0, search=6.0,
                                      pipeline_result=_pr(R, "fine:eds->sem_frame[bsd_composition]"), recovery_refs=[se, sfs, afm]))
            else:
                out.append(audit_pair("polymer", "broad: FIRE stiffness → AFM frame", afm, f.get("fire_stiffness"), px=0.0441, hp=1.5,
                                      search=3.0, pipeline_result=_pr(R, "broad:fire_stiffness->afm_frame")))
    else:
        f60, f20, f7 = sample.fields["field60"], sample.fields["field20"], sample.fields["overview700"]
        se = downsample_channel(f60.get("se"), 4, "se")
        out.append(audit_pair("superconducting_wire", "AFM 20 µm → SE 60 µm", se, f20.get("afm_topography"), px=0.06, hp=1.5,
                              pipeline_result=_pr(R, "field20:afm_topography->se60")))
        sc = _pr(R, "field60:afm_labelled_60um->se60 (scale-corrected)").get("scale", 0.337) or 0.337
        out.append(audit_pair("superconducting_wire", "'60 µm' AFM (scale-corrected) → SE 60 µm", se, f60.get("afm_labelled_60um"),
                              px=0.06, hp=1.5, mov_scale=sc, pipeline_result=_pr(R, "field60:afm_labelled_60um->se60 (scale-corrected)")))
        out.append(audit_pair("superconducting_wire", "EDS Nb 60 µm → SE 60 µm", se, f60.get("eds_Nb"), px=0.06, hp=1.5,
                              pipeline_result=_pr(R, "field60:eds_Nb->se60")))
        out.append(audit_pair("superconducting_wire", "overview: EDS Cu → SE 700 µm", f7.get("se"), f7.get("eds_Cu"), px=1.4,
                              rep="gradmag", hp=40.0, search=40.0, pipeline_result=_pr(R, "overview700:eds_Cu->se700"),
                              recovery_refs=[]))
    return out


# ------------------------------------------------------------------------------------------------ reporting
def write_audit(out_root, materials=("brass", "polymer", "superconducting_wire")) -> dict:
    import json
    from pathlib import Path
    from ..ingestion.loaders import load_sample
    out_root = Path(out_root)
    vdir = out_root / "validation"
    vdir.mkdir(parents=True, exist_ok=True)
    allres = {}
    for m in materials:
        R = json.load(open(out_root / m / "registration.json", encoding="utf-8")) if (out_root / m / "registration.json").exists() else {}
        audits = audit_material(load_sample(m), R)
        allres[m] = [a.to_dict() for a in audits]
        with open(vdir / f"registration_audit_{m}.json", "w", encoding="utf-8") as f:
            json.dump(_clean_json(allres[m]), f, indent=1, default=str, ensure_ascii=False)
    (vdir / "registration_audit.md").write_text(_audit_markdown(allres), encoding="utf-8")
    return allres


def _clean_json(o):
    if isinstance(o, dict):
        return {str(k): _clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_json(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def _f(v, nd=3):
    try:
        return "n/a" if v is None or not np.isfinite(float(v)) else f"{float(v):.{nd}g}"
    except (TypeError, ValueError):
        return str(v)


def _audit_markdown(allres: dict) -> str:
    L = ["# Registration audit (generated by `python run.py --validate`)", "",
         "Every material/modality pair was re-examined with independent method families. Decision rules "
         "(`src/registration/audit.py`): **ACCEPTED** = strong intensity peak (z ≥ 8), ≥ 1 independent method family "
         "agreeing within tolerance, stable under preprocessing/initialisation changes, and no inconsistent landmarks "
         "or excess non-rigid residual; **ACCEPTED_WITH_LIMITATIONS** = strong and stable but lacking independent "
         "confirmation (or recovered by two independent recovery routes); **REJECTED** = otherwise, after recovery "
         "attempts. Tolerance = max(3σ of the independent ROI shift-field estimate, 2 working pixels, ½ native moving pixel).",
         "", "The audit is additive: pipeline transforms and results were not changed. Discrepancies are listed.", ""]
    L.append("| Material | Pair | Decision | Consensus offset (µm) | σ (µm) | Tolerance (µm) | Methods OK | Landmarks | Non-rigid RMS (µm) | Pipeline consistency |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for m, audits in allres.items():
        for a in audits:
            okm = ", ".join(x["family"] for x in a["methods"] if x["status"] == "ok") or "none"
            lm = a["landmark"]
            lms = (f"{lm['n_matched']} matched, RMS {_f(lm['rms_residual_um'])}" + ("" if lm.get("match_significant") else " (not above chance)")) \
                if lm.get("status") == "ok" else lm.get("status", "n/a")
            ld = a["local_distortion"]
            off = a["consensus_offset_um"]
            L.append(f"| {m} | {a['pair']} | **{a['decision']}** | {'n/a' if not off else f'({off[0]:.2f}, {off[1]:.2f})'} | "
                     f"{_f(a['consensus_sigma_um'])} | {_f(a['tolerance_um'])} | {okm} | {lms} | "
                     f"{_f(ld.get('nonrigid_residual_rms_um')) if ld.get('status') == 'ok' else ld.get('status', 'n/a')} | {a['pipeline_consistency']} |")
    L += ["", "## Per-pair details", ""]
    for m, audits in allres.items():
        for a in audits:
            L.append(f"### {m} — {a['pair']}: {a['decision']}")
            L.append(f"- Image characteristics: {a['image_characteristics']}")
            for x in a["methods"]:
                L.append(f"- Method `{x['method']}` ({x['family']}): **{x['status']}**"
                         + (f", offset ({x['offset_um'][0]:.3f}, {x['offset_um'][1]:.3f}) µm" if x.get("offset_um") else "")
                         + (f", scale {x['scale']:.4f}, rotation {x['rotation_deg']:.2f}°" if x.get("scale") and x.get("rotation_deg") else "")
                         + f"; metrics {{{', '.join(f'{k}: {_f(v)}' for k, v in x['metrics'].items() if not isinstance(v, (list, dict, tuple)))}}}"
                         + (f"; {x['note']}" if x.get("note") else ""))
            if a["sensitivity"]:
                L.append(f"- Sensitivity: max deviation {_f(a['sensitivity'].get('max_deviation_um'))} µm over "
                         f"{len(a['sensitivity'].get('variants', []))} preprocessing/initialisation variants "
                         f"({a['sensitivity'].get('n_variants_failed')} failed)")
            if a["agreement"]:
                L.append(f"- Method agreement (pairwise µm): {{{', '.join(f'{k}: {_f(v)}' for k, v in a['agreement'].get('pairwise_distance_um', {}).items())}}}")
            L.append(f"- Allowed uses: {', '.join(a['allowed_uses'])}")
            L.append(f"- Reasons: {'; '.join(a['reasons']) or 'all criteria met'}")
            if a["recovery_attempts"]:
                L.append("- Recovery attempts: " + "; ".join(f"{r['attempt']} → {r['status']}" + (f" (z {_f(r.get('z'))})" if r.get('z') is not None else "")
                                                             for r in a["recovery_attempts"]))
            if a["recommended_recovery_action"]:
                L.append(f"- **Recommended recovery action:** {a['recommended_recovery_action']}")
            L.append(f"- Pipeline: {a['pipeline_consistency']}")
            L.append("")
    return "\n".join(L)
