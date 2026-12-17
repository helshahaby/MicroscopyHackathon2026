"""Automatic feature discovery on reference-grid stacks.

Shared algorithms (``segmentation.py``) + documented material-specific parameter sets (``CONFIGS``).  Feature types
are *descriptive* ("dark compact region") with a hedged candidate interpretation; identities are never asserted.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Optional

import numpy as np
from scipy import ndimage as ndi
from skimage import measure, filters

from ..registration.workspace import GridStack
from ..registration.core import resample_to_frame
from .segmentation import (DEFAULT_PERTURBATIONS, detect_blobs, gmm_classify, isolation_forest_scores,
                           segmentation_stability, sparse_count_hotspots)

# ------------------------------------------------------------------ material-specific parameters (documented)
CONFIGS = {
    "brass": {
        "blob_channel": "bsd_sum", "z_thr": 5.0, "bg_um": 3.0, "smooth_px": 2.0, "min_area_um2": 0.04,
        "split_min_distance_um": None, "polarities": ("dark", "bright"),
        "phase_features": ["eds_Cu_fraction_L", "eds_Cu_fraction_K"], "phase_components": 2,
        "anomaly_channels": ["bsd_sum", "se", "bsd_composition", "eds_Cu_fraction_L"], "anomaly_bin_px": 10,
        "rationale": "BSD sum has the best SNR for inclusions/pits; phases are invisible in BSD/SE (Z_Cu≈Z_Zn) so "
                     "they are classified from EDS line-intensity fractions.",
    },
    "polymer_fine": {
        "blob_channel": "bsd_composition", "z_thr": 4.0, "bg_um": 3.0, "smooth_px": 2.0, "min_area_um2": 0.05,
        "split_min_distance_um": 0.32, "polarities": ("dark", "bright"),
        "phase_features": ["fire_adhesion", "fire_stiffness"], "phase_components": 2,
        "anomaly_channels": ["bsd_composition", "se", "bsd_sfs_height"], "anomaly_bin_px": 10,
        "rationale": "Round domains are clearest in BSD composition; FIRE mechanical maps (relative) separate soft/stiff "
                     "phases inside the AFM field; watershed splits touching domains.",
    },
    "polymer_broad": {
        "blob_channel": "bsd_composition", "z_thr": 4.0, "bg_um": 3.0, "smooth_px": 2.0, "min_area_um2": 0.05,
        "split_min_distance_um": None, "polarities": ("dark", "bright"),
        "phase_features": ["bsd_composition_smooth"], "phase_components": 2,
        "anomaly_channels": ["bsd_composition", "se", "bsd_sfs_height"], "anomaly_bin_px": 10,
        "rationale": "Large phase boundary separated by a 2-class GMM on smoothed BSD composition.",
    },
    "wire_field60": {
        "blob_channel": "se", "z_thr": 5.0, "bg_um": 4.0, "smooth_px": 1.0, "min_area_um2": 0.1,
        "split_min_distance_um": None, "polarities": ("dark",),
        "filament_channel": "eds_Nb", "filament_min_area_um2": 0.3, "filament_split_um": 0.5,
        "ta_channel": "eds_Ta", "ta_min_area_um2": 0.05,
        "anomaly_channels": ["se", "eds_Cu", "eds_Nb", "eds_Sn"], "anomaly_bin_px": 8,
        "rationale": "Filaments segmented from registered EDS Nb (Otsu + watershed); SE dark blobs = void/crack candidates; "
                     "Ta-rich spots from the Ta map.",
    },
    "wire_overview700": {
        "region_features": ["eds_Cu", "eds_Nb", "eds_Sn"], "region_components": 3, "region_smooth_px": 3.0,
        "contaminant_channels": ["eds_O", "eds_Si", "eds_Al"], "contaminant_z": 8.0, "min_area_um2": 25.0,
        "rationale": "Cross-section architecture from a 3-class GMM on Cu/Nb/Sn maps; O/Si/Al hot spots as contamination candidates.",
    },
}


@dataclass
class Feature:
    feature_id: str
    material: str
    field: str
    layer: str
    label: int
    feature_type: str
    candidate_interpretation: str
    detection_method: str
    centroid_px: tuple[float, float]
    centroid_um: tuple[float, float]
    bbox_px: tuple[int, int, int, int]
    area_px: int
    detection_confidence: float = float("nan")      # fraction of perturbations reproducing the feature (IoU>0.5)
    stability_iou: float = float("nan")
    area_cv: float = float("nan")
    classification_confidence: float = float("nan")  # e.g. mean GMM posterior
    anomaly_score: float = float("nan")
    touches_border: bool = False
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DetectionResult:
    material: str
    field: str
    labels: dict[str, np.ndarray] = field(default_factory=dict)
    features: list[Feature] = field(default_factory=list)
    maps: dict[str, np.ndarray] = field(default_factory=dict)
    summary: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)


def _px(gs: GridStack, um: float) -> float:
    return um / gs.pixel_um


def _blob_detector(gs: GridStack, ch: str, pol: str, cfg: dict, mask=None):
    def run(z_scale=1.0, smooth_scale=1.0, bg_scale=1.0):
        lab, _ = detect_blobs(gs.layers[ch], pol, cfg["z_thr"] * z_scale, _px(gs, cfg["bg_um"]) * bg_scale,
                              cfg["smooth_px"] * smooth_scale, max(int(cfg["min_area_um2"] / gs.pixel_um ** 2), 5),
                              int(_px(gs, cfg["split_min_distance_um"])) if cfg.get("split_min_distance_um") else None,
                              mask=mask)
        return lab
    return run


def _features_from_labels(gs: GridStack, lab: np.ndarray, layer: str, prefix: str, method: str,
                          typer, stab: Optional[dict] = None, start: int = 1) -> list[Feature]:
    feats = []
    H, W = lab.shape
    for i, p in enumerate(measure.regionprops(lab), start=start):
        cy, cx = p.centroid
        r0, c0, r1, c1 = p.bbox
        ftype, interp = typer(p)
        f = Feature(f"{prefix}-{i:03d}", gs.material, gs.field, layer, int(p.label), ftype, interp, method,
                    (float(cx), float(cy)), gs.geometry.pixel_to_world(cx, cy), (int(r0), int(c0), int(r1), int(c1)),
                    int(p.area), touches_border=bool(r0 == 0 or c0 == 0 or r1 == H or c1 == W))
        if stab and p.label in stab:
            f.detection_confidence = stab[p.label]["detection_rate"]
            f.stability_iou = stab[p.label]["stability_iou"]
            f.area_cv = stab[p.label]["area_cv"]
        feats.append(f)
    return feats


def _morph_typer(gs: GridStack, polarity: str, big_um2: float = 5.0):
    def typer(p):
        area = p.area * gs.pixel_um ** 2
        major = p.axis_major_length * gs.pixel_um
        minor = max(p.axis_minor_length * gs.pixel_um, 1e-9)
        if area >= big_um2 and polarity == "dark":
            return "dark compact region", "inclusion / second-phase particle / void candidate"
        if area >= big_um2:
            return "bright extended region", "raised region / particle / different phase candidate"
        if major / minor > 4 and major > 2.0:
            return f"{polarity} linear feature", "polishing scratch / linear surface feature candidate"
        if polarity == "dark":
            return "dark small blob", "pit / void / small inclusion candidate"
        return "bright small blob", "protrusion / particle / edge-effect candidate"
    return typer


def _anomaly(gs: GridStack, cfg: dict) -> Optional[np.ndarray]:
    chans = [c for c in cfg.get("anomaly_channels", []) if c in gs.layers]
    if len(chans) < 2:
        return None
    return isolation_forest_scores([gs.layers[c] for c in chans], cfg["anomaly_bin_px"])


def _attach_anomaly(feats: list[Feature], labels: dict, score: Optional[np.ndarray]):
    if score is None:
        return
    for f in feats:
        m = labels[f.layer] == f.label
        if m.any():
            v = score[m]
            v = v[np.isfinite(v)]
            if v.size:
                f.anomaly_score = float(np.percentile(v, 90))


def _blob_layers(gs: GridStack, cfg: dict, prefix: str, res: DetectionResult, mask=None, stability: bool = True):
    feats = []
    for pol in cfg["polarities"]:
        det = _blob_detector(gs, cfg["blob_channel"], pol, cfg, mask)
        lab = det()
        stab = segmentation_stability(lab, det, DEFAULT_PERTURBATIONS) if stability and lab.max() else {}
        layer = f"blobs_{pol}"
        res.labels[layer] = lab
        feats += _features_from_labels(gs, lab, layer, f"{prefix}-{pol[0].upper()}",
                                       f"hysteresis robust-z ({cfg['blob_channel']}, {pol}, z≥{cfg['z_thr']})",
                                       _morph_typer(gs, pol), stab)
    return feats


# ------------------------------------------------------------------ material pipelines
def discover_brass(gs: GridStack, stability: bool = True) -> DetectionResult:
    cfg = CONFIGS["brass"]
    res = DetectionResult("brass", gs.field, config=cfg)
    res.features = _blob_layers(gs, cfg, "BR", res, stability=stability)
    # EDS phase classification on the native EDS grid (bulk pixels; low-count pixels flagged)
    nat = gs.extras.get("eds_native")
    if nat is not None:
        tot = nat["total_counts"]
        bulk = tot > 0.7 * np.median(tot)
        X = np.stack([nat["Cu_fraction_L"].ravel(), nat["Cu_fraction_K"].ravel()], 1)
        Xb = X.copy()
        Xb[~bulk.ravel()] = np.nan
        g = gmm_classify(Xb, cfg["phase_components"])
        lab_e = g["labels"].reshape(tot.shape)
        post = g["posterior_max"].reshape(tot.shape)
        res.maps["eds_phase_native"] = lab_e
        res.maps["eds_phase_posterior_native"] = post
        egeo = gs.extras["eds_geometry"]
        T = gs.extras.get("eds_transform")
        lab_ref = resample_to_frame(lab_e.astype(float), egeo, gs.geometry, gs.shape, transform=T, order=0)
        post_ref = resample_to_frame(post, egeo, gs.geometry, gs.shape, transform=T, order=1)
        res.maps["eds_phase"] = lab_ref
        res.maps["eds_phase_posterior"] = post_ref
        names = {0: "Zn-richer phase (lower Cu line fraction)", 1: "Cu-richer phase (higher Cu line fraction)"}
        px_e = abs(egeo.pixel_x_um) * abs(egeo.pixel_y_um)
        res.summary["eds_phase_model"] = {
            "features": "[Cu_fraction_L, Cu_fraction_K]", "means": g["means"], "weights": g["weights"],
            "bic_2_components": g["bic"], "bic_1_component": g["bic_1"],
            "bic_supports_two_phases": bool(g["bic"] < g["bic_1"] - 10),
            "area_fraction_native_field": {names[k]: float(((lab_e == k) & bulk).sum() / bulk.sum()) for k in (0, 1)},
            "area_um2_native_field": {names[k]: float(((lab_e == k) & bulk).sum() * px_e) for k in (0, 1)},
            "low_count_pixels_excluded": int((~bulk).sum()),
            "note": "Intensity fractions, not concentrations; names describe relative line intensities only."}
        # phase domains (on reference grid) and phase boundary segments
        pl = np.full(gs.shape, 0, np.int32)
        start = len(res.features) + 1
        domains = []
        for k in (0, 1):
            lk, n = ndi.label(np.nan_to_num(lab_ref, nan=-1) == k)
            for p in measure.regionprops(lk):
                if p.area * gs.pixel_um ** 2 < 1.0:
                    continue
                pl[lk == p.label] = len(domains) + 1
                domains.append((k, p))
        res.labels["eds_phase_domains"] = pl
        dfeats = _features_from_labels(gs, pl, "eds_phase_domains", "BR-PH", "GMM on EDS line fractions (2 classes)",
                                       lambda p: ("compositional phase domain", names[int(np.nanmedian(lab_ref[pl == p.label]))]))
        for f in dfeats:
            m = pl == f.label
            f.classification_confidence = float(np.nanmean(post_ref[m]))
            f.extra["phase_class"] = int(np.nanmedian(lab_ref[m]))
        res.features += dfeats
        # boundary: pixels whose 3×3 neighbourhood contains both classes (on reference grid)
        L = np.nan_to_num(lab_ref, nan=-1)
        mx = ndi.maximum_filter(L, 3)
        mn = ndi.minimum_filter(np.where(L < 0, 9, L), 3)
        boundary = (mx == 1) & (mn == 0)
        boundary = ndi.binary_dilation(boundary, iterations=int(_px(gs, 0.25)))
        bl, nb = ndi.label(boundary)
        bfeats = []
        for p in measure.regionprops(bl):
            if p.axis_major_length * gs.pixel_um < 2.0:
                bl[bl == p.label] = 0
        bl = measure.label(bl > 0)
        res.labels["eds_phase_boundaries"] = bl.astype(np.int32)
        bfeats = _features_from_labels(gs, bl, "eds_phase_boundaries", "BR-PB", "class change in EDS phase map",
                                       lambda p: ("compositional phase boundary", "interface between the two EDS phases"))
        for f in bfeats:
            m = bl == f.label
            f.classification_confidence = float(np.nanmean(post_ref[m]))
            f.extra["boundary_length_um"] = float(measure.regionprops(m.astype(int))[0].axis_major_length * gs.pixel_um)
        res.features += bfeats
    score = _anomaly(gs, cfg)
    if score is not None:
        res.maps["anomaly_score"] = score
        _attach_anomaly(res.features, res.labels, score)
    return res


def discover_polymer(gs: GridStack, stability: bool = True) -> DetectionResult:
    key = f"polymer_{gs.field}"
    cfg = CONFIGS[key]
    res = DetectionResult("polymer", gs.field, config=cfg)
    feats = _blob_layers(gs, cfg, f"PO{gs.field[0].upper()}", res, stability=stability)
    for f in feats:
        if f.layer == "blobs_dark":
            f.feature_type = "dark domain (BSD composition)"
            f.candidate_interpretation = "phase-separated polymer domain candidate"
        elif f.feature_type.startswith("bright"):
            f.candidate_interpretation = "bright domain / surface particle / debris candidate"
    res.features = feats
    if gs.field == "fine" and gs.has("fire_adhesion", "fire_stiffness"):
        ad, st = gs.layers["fire_adhesion"], gs.layers["fire_stiffness"]
        m = np.isfinite(ad) & np.isfinite(st)
        sm = lambda a: ndi.gaussian_filter(np.nan_to_num(a, nan=np.nanmedian(a)), 2)
        X = np.stack([sm(ad)[m], np.log(np.clip(sm(st)[m], 1, None))], 1)
        sub = np.zeros(m.sum(), bool)
        sub[:: max(1, m.sum() // 60000)] = True   # deterministic subsample for fitting speed
        from sklearn.mixture import GaussianMixture
        gm = GaussianMixture(2, random_state=0, n_init=3).fit(X[sub])
        order = np.argsort(gm.means_[:, 0])
        post = gm.predict_proba(X)[:, order]
        cls = np.full(gs.shape, np.nan)
        cls[m] = np.argmax(post, 1)
        pm = np.full(gs.shape, np.nan)
        pm[m] = post.max(1)
        res.maps["fire_phase"] = cls
        res.maps["fire_phase_posterior"] = pm
        res.summary["fire_phase_model"] = {"features": "[adhesion (nN, uncalibrated), log stiffness (uncalibrated)]",
                                           "means": gm.means_[order].tolist(), "weights": gm.weights_[order].tolist(),
                                           "class_0": "lower-adhesion class", "class_1": "higher-adhesion class",
                                           "note": "Relative mechanical classes only; FIRE is uncalibrated."}
        for f in res.features:
            mm = res.labels[f.layer] == f.label
            v = cls[mm]
            v = v[np.isfinite(v)]
            if v.size > 0.5 * mm.sum():
                f.extra["fire_class_fraction_low_adhesion"] = float((v == 0).mean())
                f.classification_confidence = float(np.nanmean(pm[mm]))
    if gs.field == "broad" and "bsd_composition" in gs.layers:
        a = gs.layers["bsd_composition"]
        s = ndi.gaussian_filter(np.nan_to_num(a, nan=np.nanmedian(a)), _px(gs, 0.6))
        X = s.reshape(-1, 1)
        from sklearn.mixture import GaussianMixture
        gm = GaussianMixture(2, random_state=0).fit(X[::7])
        order = np.argsort(gm.means_[:, 0])
        post = gm.predict_proba(X)[:, order]
        cls = np.argmax(post, 1).reshape(gs.shape)
        res.maps["bsd_region_class"] = cls.astype(float)
        res.maps["bsd_region_posterior"] = post.max(1).reshape(gs.shape)
        L = cls
        boundary = (ndi.maximum_filter(L, 3) != ndi.minimum_filter(L, 3))
        boundary = ndi.binary_dilation(boundary, iterations=3)
        bl = measure.label(boundary)
        for p in measure.regionprops(bl):
            if p.axis_major_length * gs.pixel_um < 5.0:
                bl[bl == p.label] = 0
        bl = measure.label(bl > 0).astype(np.int32)
        res.labels["region_boundaries"] = bl
        bf = _features_from_labels(gs, bl, "region_boundaries", "POB-RB", "2-class GMM on smoothed BSD composition",
                                   lambda p: ("large-scale contrast boundary", "phase boundary candidate (identity unverified)"))
        for f in bf:
            mm = bl == f.label
            f.classification_confidence = float(np.mean(res.maps["bsd_region_posterior"][mm]))
            f.extra["boundary_length_um"] = float(measure.regionprops(mm.astype(int))[0].axis_major_length * gs.pixel_um)
        res.features += bf
    score = _anomaly(gs, cfg)
    if score is not None:
        res.maps["anomaly_score"] = score
        _attach_anomaly(res.features, res.labels, score)
    return res


def discover_wire(gs: GridStack, stability: bool = True) -> DetectionResult:
    if gs.field == "overview700":
        return _discover_wire_overview(gs)
    cfg = CONFIGS["wire_field60"]
    res = DetectionResult("superconducting_wire", gs.field, config=cfg)
    feats = _blob_layers(gs, cfg, "WI-V", res, stability=stability)
    for f in feats:
        f.feature_type = "dark SE region"
        f.candidate_interpretation = "void / crack / pull-out candidate"
    # filaments from registered Nb map
    if cfg["filament_channel"] in gs.layers:
        nb = gs.layers[cfg["filament_channel"]]
        fin = np.isfinite(nb)

        def fil(thr_scale=1.0, smooth_scale=1.0, **_):
            s = ndi.gaussian_filter(np.nan_to_num(nb, nan=0.0), 1.0 * smooth_scale)
            t = filters.threshold_otsu(s[fin]) * thr_scale
            b = (s > t) & fin
            b = ndi.binary_opening(b, iterations=1)
            from .segmentation import _remove_small as remove_small_objects
            from skimage.segmentation import watershed
            from skimage.feature import peak_local_max
            b = remove_small_objects(b, int(cfg["filament_min_area_um2"] / gs.pixel_um ** 2))
            d = ndi.distance_transform_edt(b)
            l0, _ = ndi.label(b)
            pk = peak_local_max(d, min_distance=int(_px(gs, cfg["filament_split_um"])), labels=l0, exclude_border=False)
            mk = np.zeros_like(l0)
            mk[tuple(pk.T)] = np.arange(1, len(pk) + 1)
            return watershed(-d, mk, mask=b).astype(np.int32)
        lab = fil()
        pert = [{"thr_scale": 0.9}, {"thr_scale": 1.1}, {"smooth_scale": 0.7}, {"smooth_scale": 1.4}]
        stab = segmentation_stability(lab, fil, pert) if stability else {}
        res.labels["filaments"] = lab
        ff = _features_from_labels(gs, lab, "filaments", "WI-F", "Otsu + watershed on registered EDS Nb map",
                                   lambda p: ("Nb-rich filament region", "Nb/Nb3Sn filament (identity from EDS Nb only)"), stab)
        res.features += ff
        res.summary["filament_count"] = len(ff)
        res.summary["filament_area_fraction"] = float((lab > 0).sum() / fin.sum())
    if cfg["ta_channel"] in gs.layers:
        lab_ta, tstat = sparse_count_hotspots(gs.layers[cfg["ta_channel"]], window_px=9,
                                              min_area_px=max(int(cfg["ta_min_area_um2"] / gs.pixel_um ** 2), 4))
        res.summary["ta_hotspot_test"] = tstat
        res.labels["ta_spots"] = lab_ta
        res.features += _features_from_labels(gs, lab_ta, "ta_spots", "WI-T", "Poisson event-density test on sparse EDS Ta map (Bonferroni)",
                                              lambda p: ("Ta-signal hot spot", "Ta-rich particle candidate (Ta Mα/Si Kα overlap possible)"))
    score = _anomaly(gs, cfg)
    if score is not None:
        res.maps["anomaly_score"] = score
        _attach_anomaly(res.features, res.labels, score)
    return res


def _discover_wire_overview(gs: GridStack) -> DetectionResult:
    cfg = CONFIGS["wire_overview700"]
    res = DetectionResult("superconducting_wire", gs.field, config=cfg)
    chans = [c for c in cfg["region_features"] if c in gs.layers]
    S = [ndi.gaussian_filter(np.nan_to_num(gs.layers[c], nan=0.0), cfg["region_smooth_px"]) for c in chans]
    X = np.stack([s.ravel() for s in S], 1)
    from sklearn.mixture import GaussianMixture
    gm = GaussianMixture(cfg["region_components"], random_state=0, n_init=3).fit(X[::5])
    order = np.argsort(gm.means_[:, 0])
    post = gm.predict_proba(X)[:, order]
    cls = np.argmax(post, 1).reshape(gs.shape)
    res.maps["region_class"] = cls.astype(float)
    res.maps["region_posterior"] = post.max(1).reshape(gs.shape)
    means = gm.means_[order]
    names = {}
    for k in range(len(order)):
        d = dict(zip(chans, means[k]))
        if d.get("eds_Cu", 0) == max(m[chans.index("eds_Cu")] for m in means):
            names[k] = "Cu-dominated region (stabiliser candidate)"
        elif d.get("eds_Nb", 0) == max(m[chans.index("eds_Nb")] for m in means):
            names[k] = "Nb/Sn-bearing region (filament core candidate)"
        else:
            names[k] = "low Cu/Nb/Sn signal region (mount/background candidate)"
    res.summary["region_model"] = {"channels": chans, "means": means.tolist(), "names": names,
                                   "area_fraction": {names[k]: float((cls == k).mean()) for k in names}}
    pl = np.zeros(gs.shape, np.int32)
    n = 0
    for k in names:
        lk, _ = ndi.label(cls == k)
        for p in measure.regionprops(lk):
            if p.area * abs(gs.geometry.pixel_x_um * gs.geometry.pixel_y_um) < 500:
                continue
            n += 1
            pl[lk == p.label] = n
    res.labels["regions"] = pl
    rf = _features_from_labels(gs, pl, "regions", "WO-R", "3-class GMM on Cu/Nb/Sn maps",
                               lambda p: ("architectural region", names[int(np.median(cls[pl == p.label]))]))
    for f in rf:
        f.classification_confidence = float(np.mean(res.maps["region_posterior"][pl == f.label]))
    res.features += rf
    k0 = len(res.features)
    for c in cfg["contaminant_channels"]:
        if c not in gs.layers:
            continue
        a = gs.layers[c]
        if np.mean(np.nan_to_num(a) == 0) > 0.5:      # sparse event map → Poisson test
            lab, st_ = sparse_count_hotspots(a, window_px=9, min_area_px=max(int(cfg["min_area_um2"] / abs(gs.geometry.pixel_x_um * gs.geometry.pixel_y_um)), 4))
            res.summary[f"hotspot_test_{c}"] = st_
        else:
            lab, _ = detect_blobs(a, "bright", cfg["contaminant_z"], 40, 1.5,
                                  max(int(cfg["min_area_um2"] / abs(gs.geometry.pixel_x_um * gs.geometry.pixel_y_um)), 4))
        layer = f"hotspots_{c}"
        res.labels[layer] = lab
        res.features += _features_from_labels(gs, lab, layer, f"WO-{c.split('_')[1]}", f"hysteresis robust-z on {c}",
                                              lambda p, c=c: (f"{c.split('_')[1]} signal region",
                                                              "contamination / polishing residue / oxide candidate, or "
                                                              "map artefact of an instrument-normalised weak element"))
    return res


def discover(gs: GridStack, stability: bool = True) -> DetectionResult:
    if gs.material == "brass":
        return discover_brass(gs, stability)
    if gs.material == "polymer":
        return discover_polymer(gs, stability)
    return discover_wire(gs, stability)
