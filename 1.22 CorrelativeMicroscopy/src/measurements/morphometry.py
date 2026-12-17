"""Per-feature quantitative measurements in physical units.

Geometry: area = N·px·py; perimeter from skimage's 4-connected crofton-free estimate scaled by √(px·py) (exact for
isotropic pixels; flagged as approximate otherwise); equivalent diameter √(4A/π); ellipse axes from second moments;
circularity 4πA/P² (≤1); solidity A/A_convex.  Features touching the field border are flagged (lower bounds).

Contrast: for every registered layer, median inside vs. median of a surrounding annulus (gap 2 px, width ≥0.4 µm),
and a robust z = Δ / (MAD_ring·1.4826 / √n_eff) where n_eff counts *independent native pixels* of that layer
(oversampled layers are not allowed to inflate significance).

Unavailable measurements are reported as None with a reason — never imputed.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import ndimage as ndi
from skimage import measure

from ..detection.discover import DetectionResult, Feature
from ..registration.workspace import GridStack

# X-ray generation range (Kanaya–Okayama): R[µm] = 0.0276·A·E^1.67 / (Z^0.89·ρ), E in keV, ρ in g/cm³
MATERIAL_XRAY = {"brass": {"A": 64.4, "Z": 29.4, "rho": 8.5, "E_keV": 15.0},
                 "superconducting_wire": {"A": 80.0, "Z": 36.0, "rho": 8.5, "E_keV": 15.0},
                 "polymer": {"A": 13.0, "Z": 5.6, "rho": 1.0, "E_keV": 15.0}}


def kanaya_okayama_um(A: float, Z: float, rho: float, E_keV: float) -> float:
    return 0.0276 * A * E_keV ** 1.67 / (Z ** 0.89 * rho)


def _crop(mask_full: np.ndarray, bbox, pad: int):
    r0, c0, r1, c1 = bbox
    H, W = mask_full.shape
    sl = (slice(max(r0 - pad, 0), min(r1 + pad, H)), slice(max(c0 - pad, 0), min(c1 + pad, W)))
    return sl


def geometry(mask: np.ndarray, px: float, py: float) -> dict:
    p = measure.regionprops(mask.astype(np.uint8))[0]
    pa = abs(px * py)
    area = p.area * pa
    s = np.sqrt(pa)
    per = measure.perimeter(mask, neighborhood=8) * s
    circ = float(min(4 * np.pi * area / per ** 2, 1.0)) if per > 0 else float("nan")
    return {"area_um2": float(area), "perimeter_um": float(per), "equivalent_diameter_um": float(np.sqrt(4 * area / np.pi)),
            "major_axis_um": float(p.axis_major_length * s), "minor_axis_um": float(p.axis_minor_length * s),
            "aspect_ratio": float(p.axis_major_length / max(p.axis_minor_length, 1e-9)), "circularity": circ,
            "solidity": float(p.solidity), "orientation_deg": float(np.degrees(p.orientation)),
            "geometry_note": "isotropic pixels" if abs(abs(px) - abs(py)) / abs(px) < 1e-3 else
            "anisotropic pixels: perimeter/axes approximate (geometric-mean pitch)"}


def ring_mask(mask: np.ndarray, gap_px: int, width_px: int) -> np.ndarray:
    d1 = ndi.binary_dilation(mask, iterations=gap_px)
    d2 = ndi.binary_dilation(d1, iterations=width_px)
    return d2 & ~d1


def layer_contrast(a: np.ndarray, inner: np.ndarray, ring: np.ndarray, oversampling: float) -> Optional[dict]:
    fin = np.isfinite(a)
    i = inner & fin
    r = ring & fin
    if i.sum() < max(3, 0.5 * inner.sum()) or r.sum() < 5:
        return None
    vi, vr = a[i], a[r]
    mad = 1.4826 * np.median(np.abs(vr - np.median(vr))) + 1e-12
    n_eff_i = max(i.sum() / oversampling, 1.0)
    n_eff_r = max(r.sum() / oversampling, 1.0)
    d = float(np.median(vi) - np.median(vr))
    se = float(1.253 * np.sqrt(np.var(vi) / n_eff_i + np.var(vr) / n_eff_r))
    return {"median_inside": float(np.median(vi)), "mean_inside": float(vi.mean()), "std_inside": float(vi.std()),
            "median_surround": float(np.median(vr)), "difference": d, "difference_se": se,
            "z": float(d / se) if se > 0 else float("nan"), "contrast_vs_surround_spread": float(d / mad),
            "n_eff_inside": float(n_eff_i)}


def measure_feature(f: Feature, det: DetectionResult, gs: GridStack, ctx: dict) -> dict:
    lab = det.labels[f.layer]
    px, py = abs(gs.geometry.pixel_x_um), abs(gs.geometry.pixel_y_um)
    ring_w = max(int(round(0.4 / px)), 4)
    sl = _crop(lab, f.bbox_px, ring_w + 4)
    m = lab[sl] == f.label
    out = {"feature_id": f.feature_id, "material": f.material, "field": f.field, "feature_type": f.feature_type,
           "candidate_interpretation": f.candidate_interpretation, "centroid_x_um": f.centroid_um[0],
           "centroid_y_um": f.centroid_um[1], "centroid_col_px": f.centroid_px[0], "centroid_row_px": f.centroid_px[1],
           "touches_border": f.touches_border, "detection_confidence": f.detection_confidence,
           "stability_iou": f.stability_iou, "area_cv": f.area_cv, "classification_confidence": f.classification_confidence,
           "anomaly_score": f.anomaly_score}
    out.update(geometry(m, px, py))
    if f.touches_border:
        out["geometry_note"] += "; touches field border → area/axes are lower bounds"
    ring = ring_mask(m, 2, ring_w)
    contrasts = {}
    for key, a in gs.layers.items():
        if key.endswith("_sigma"):
            continue
        over = max((gs.native_pixel_um.get(key, px) / px) ** 2, 1.0)
        c = layer_contrast(a[sl], m, ring, over)
        if c is None:
            st = gs.reg_status.get(key, "")
            contrasts[key] = {"status": "not_in_field" if np.isfinite(a[sl][m]).mean() < 0.5 else "insufficient_surround",
                              "registration_status": st}
            continue
        c["units"] = gs.units.get(key, "")
        c["registration_status"] = gs.reg_status.get(key, "")
        c["registration_sigma_um"] = gs.reg_sigma_um.get(key, float("nan"))
        c["native_pixel_um"] = gs.native_pixel_um.get(key, px)
        c["status"] = "measured"
        contrasts[key] = c
    out["contrasts"] = contrasts

    # ---- EDS resolution check
    eq = out["equivalent_diameter_um"]
    xr = MATERIAL_XRAY.get(f.material)
    eds_keys = [k for k in contrasts if k.startswith("eds_")]
    if xr and eds_keys:
        R = kanaya_okayama_um(**xr)
        nat = max(gs.native_pixel_um.get(eds_keys[0], px), 1e-9)
        out["eds_xray_range_um"] = R
        out["eds_independent_pixels"] = float(out["area_um2"] / nat ** 2)
        out["eds_resolution_status"] = ("resolved" if eq >= max(2 * nat, R) else
                                        "partially_resolved" if eq >= nat else "below_eds_resolution")
    # brass: own-cube Cu line fraction with Poisson-propagated SE
    if "eds_Cu_fraction_L" in contrasts and contrasts["eds_Cu_fraction_L"].get("status") == "measured":
        sig = gs.layers.get("eds_Cu_fraction_L_sigma")
        if sig is not None:
            n_ind = max(out.get("eds_independent_pixels", 1.0), 1.0)
            s_in = float(np.nanmedian(sig[sl][m])) / np.sqrt(n_ind)
            out["eds_Cu_fraction_L_inside_poisson_se"] = s_in

    # ---- AFM height (where registered AFM covers the feature)
    afm_key = next((k for k in ("afm_trace", "afm_topography") if k in gs.layers), None)
    if afm_key and contrasts.get(afm_key, {}).get("status") == "measured":
        z = gs.layers[afm_key]
        c = contrasts[afm_key]
        reg = gs.reg_sigma_um.get(afm_key, 0.0)
        noise = ctx.get("afm_single_pass_noise_um", float("nan"))
        shifts = []
        if reg and np.isfinite(reg) and reg > 0:
            k = reg / px
            for dx, dy in ((k, 0), (-k, 0), (0, k), (0, -k)):
                zs = ndi.shift(np.nan_to_num(z[sl], nan=np.nanmedian(z[sl])), (dy, dx), order=1, mode="nearest")
                ci = layer_contrast(zs, m, ring, 1.0)
                if ci:
                    shifts.append(ci["difference"])
        reg_h = float(np.std(shifts, ddof=1)) if len(shifts) > 1 else 0.0
        tot = float(np.sqrt(c["difference_se"] ** 2 + reg_h ** 2 + (noise if np.isfinite(noise) else 0) ** 2 / max(c["n_eff_inside"], 1)))
        zi = z[sl][m & np.isfinite(z[sl])]
        yy, xx = np.nonzero(m & np.isfinite(z[sl]))
        if len(zi) >= 10:
            A = np.stack([xx, yy, np.ones(len(xx))], 1)
            coef, *_ = np.linalg.lstsq(A, zi, rcond=None)
            rough = float(np.sqrt(np.mean((zi - A @ coef) ** 2)))
        else:
            rough = None
        out["afm"] = {"layer": afm_key, "height_median_um": c["median_inside"], "height_surround_um": c["median_surround"],
                      "height_difference_um": c["difference"], "height_difference_se_um": c["difference_se"],
                      "registration_induced_sd_um": reg_h, "height_difference_total_uncertainty_um": tot,
                      "local_Sq_um_plane_removed": rough, "height_max_um": float(np.max(zi)) if len(zi) else None,
                      "height_min_um": float(np.min(zi)) if len(zi) else None, "status": "measured"}
    else:
        out["afm"] = {"status": "unavailable", "reason": "feature outside registered AFM field" if afm_key else "no AFM in this field"}

    # ---- BSD-derived (relative) height estimate where available
    if "bsd_height_estimate" in gs.layers:
        c = layer_contrast(gs.layers["bsd_height_estimate"][sl], m, ring, 1.0)
        out["bsd_height_estimate"] = ({"height_difference_um": c["difference"], "status": "algorithmic estimate",
                                       "note": "AFM-calibrated BSD slopes integrated; relative only"} if c else
                                      {"status": "unavailable"})
    return out


def measure_all(det: DetectionResult, gs: GridStack, ctx: dict) -> list[dict]:
    return [measure_feature(f, det, gs, ctx) for f in det.features]


def flatten_for_csv(meas: dict, layers: list[str]) -> dict:
    row = {k: v for k, v in meas.items() if not isinstance(v, (dict, list))}
    for k, v in meas.get("afm", {}).items():
        row[f"afm_{k}"] = v
    for k, v in (meas.get("bsd_height_estimate") or {}).items():
        row[f"bsd_height_estimate_{k}"] = v
    for L in layers:
        c = meas.get("contrasts", {}).get(L, {})
        if c.get("status") == "measured":
            row[f"{L}_median_inside"] = c.get("median_inside")
            row[f"{L}_difference"] = c["difference"]
            row[f"{L}_z"] = c["z"]
        else:
            row[f"{L}_status"] = c.get("status", "unavailable")
    return row
