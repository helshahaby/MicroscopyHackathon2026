"""Explicit uncertainty framework: collects the five uncertainty categories with their sources and methods."""
from __future__ import annotations

import numpy as np


def _q(v):
    v = np.array([x for x in v if x is not None and np.isfinite(x)], float)
    if not len(v):
        return None
    return {"n": int(len(v)), "median": float(np.median(v)), "p10": float(np.percentile(v, 10)),
            "p90": float(np.percentile(v, 90))}


def build(material: str, ctx: dict, registration: dict, measurements: list[dict], interpretations: dict,
          demo1: dict, detection_summaries: dict) -> dict:
    meas = {"method": "repeated passes (AFM trace vs retrace), Poisson counting statistics (EDS), calibration residuals"}
    if ctx.get("afm_repeatability"):
        meas["afm_repeatability"] = ctx["afm_repeatability"]
    if ctx.get("eds_calibration"):
        meas["eds_energy_calibration"] = ctx["eds_calibration"].get("correction")
        meas["eds_fitted_resolution_fwhm_MnKa_eV"] = ctx["eds_calibration"].get("fitted_resolution_fwhm_MnKa_eV")
    if ctx.get("eds_pixel_fraction_sigma_median") is not None:
        meas["eds_Cu_fraction_L_sigma_per_pixel_median"] = ctx["eds_pixel_fraction_sigma_median"]
    reg = {"method": "masked-NCC bootstrap over sub-patches, alternative references, independent landmarks",
           "pairs": {k: {"status": v.get("status"), "sigma_um": v.get("sigma_um"), "offset_um": v.get("world_offset_um"),
                         "peak_ncc": v.get("peak_ncc"), "comparison": v.get("comparison")}
                     for k, v in registration.get("results", {}).items()},
           "by_construction": registration.get("by_construction", {})}
    seg = {"method": "re-segmentation under threshold/smoothing/background perturbations (IoU, area CV)",
           "detection_confidence": _q([m.get("detection_confidence") for m in measurements]),
           "area_cv": _q([m.get("area_cv") for m in measurements]),
           "n_features": len(measurements),
           "n_low_reproducibility": int(sum(1 for m in measurements if m.get("detection_confidence") is not None
                                            and np.isfinite(m["detection_confidence"]) and m["detection_confidence"] < 0.5))}
    cls = {"method": "GMM posterior probabilities (phases), heuristic hypothesis entropy (interpretation)",
           "classification_confidence": _q([m.get("classification_confidence") for m in measurements]),
           "interpretation_entropy_bits": _q([i["entropy_bits"] for i in interpretations.values()]),
           "phase_models": {k: v for k, v in detection_summaries.items()}}
    model = {"method": "competing models for the same quantity", "items": []}
    for fname, d in demo1.items():
        for m in d.get("folds", []):
            model["items"].append({"field": fname, "model": m["model"],
                                   "pooled_gx_pearson": m["pooled_out_of_fold"]["gx"].get("pearson"),
                                   "pooled_gy_pearson": m["pooled_out_of_fold"]["gy"].get("pearson"),
                                   "fold_coefficients": [f["coefficients"] for f in m["folds"]]})
        if d.get("vendor_sfs_validation"):
            model["items"].append({"field": fname, "model": "vendor shape-from-shading",
                                   "height_pearson_vs_afm": d["vendor_sfs_validation"]["absolute_um"].get("pearson"),
                                   "height_ols_slope_afm_on_vendor": d["vendor_sfs_validation"]["absolute_um"].get("ols_slope_truth_on_pred")})
    return {"material": material, "measurement_uncertainty": meas, "registration_uncertainty": reg,
            "segmentation_uncertainty": seg, "classification_uncertainty": cls, "model_uncertainty": model,
            "ground_truth": "No ground-truth labels exist for any dataset; no supervised accuracy is reported."}
