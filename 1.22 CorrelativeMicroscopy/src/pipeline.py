"""End-to-end analysis engine.  One engine powers all three demos:

  load → register → reference-grid stacks → feature discovery → BSD-vs-AFM (Demo 1) → BSD-derived height layer →
  measurements → multimodal interpretation (Demo 2) → recommendations + retrospective validation (Demo 3) →
  uncertainty → outputs (CSV/JSON/NPZ/figures).

Usage:  python run.py --material brass   (see run.py)
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy import stats

from .detection.discover import CONFIGS, discover
from .ingestion.loaders import DEFAULT_RAW, load_sample
from .measurements.morphometry import MATERIAL_XRAY, flatten_for_csv, kanaya_okayama_um, measure_all
from .multimodal.afm import height_stats, trace_retrace_repeatability
from .multimodal.bsd import analyse_bsd_vs_afm, frankot_chellappa, physical_slope_features, quadrant_signals, smooth_nan
from .multimodal.interpretation import EVIDENCE_MODEL, binary_entropy, interpret
from .recommendations.engine import ASSUMPTIONS, RELEVANCE, WEIGHTS, candidate_actions, recommend
from .registration.core import resample_to_frame, translation_matrix
from .registration.plans import register_sample
from .registration.workspace import GridStack, build_stacks
from .uncertainty import summary as unc

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and not np.isfinite(o):
        return None
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    return o


def dump(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_clean(obj), f, indent=1, default=_json_default, ensure_ascii=False)


def software_versions() -> dict:
    import cv2, plotly, scipy, skimage, sklearn, tifffile, matplotlib
    return {"python": sys.version, "platform": platform.platform(), "numpy": np.__version__, "scipy": scipy.__version__,
            "pandas": pd.__version__, "scikit-image": skimage.__version__, "scikit-learn": sklearn.__version__,
            "opencv": cv2.__version__, "tifffile": tifffile.__version__, "plotly": plotly.__version__,
            "matplotlib": matplotlib.__version__}


# --------------------------------------------------------------------------------------------- material context
def _afm_context(sample, field: str, trace_key: str, retrace_key: Optional[str]) -> dict:
    f = sample.fields[field]
    ctx = {}
    t = f.get(trace_key)
    if t is None:
        return ctx
    ctx["afm_pixel_um"] = abs(t.geometry.pixel_x_um)
    acq = t.meta.get("acquisition", {})
    if acq.get("afm_lineFrequency"):
        ctx["afm_line_rate_hz"] = float(acq["afm_lineFrequency"])
    if retrace_key and f.get(retrace_key) is not None:
        rep = trace_retrace_repeatability(t.data, f.get(retrace_key).data, abs(t.geometry.pixel_x_um))
        ctx["afm_repeatability"] = rep
        ctx["afm_single_pass_noise_um"] = rep["single_pass_noise_estimate_um"]
    return ctx


def _bsd_azimuths(sample) -> Optional[dict]:
    pipe = sample.provider_metadata.get("bsd_pipeline")
    if not pipe:
        return None
    for c in pipe:
        if c["name"] == "Shape From Shading Height":
            p = c["parameters"]
            return {k: float(p[f"{k} Channel Azimuth"]) for k in ("NE", "NW", "SE", "SW")}
    return None


def _polymer_azimuths(sample, field: str) -> Optional[dict]:
    """Polymer sidecars: decode the stored SfS component of the BSD pipeline if present."""
    from .ingestion.metadata import load_json, pipeline_components
    rel = {"fine": "fine_area/SEM_BSD_AFM/bsd_ne.json", "broad": "broad_area/SEM_BSD_AFM/bsd_ne_broad.json"}[field]
    p = sample.raw_root / "FusionScope_Hackathon_Polymer_Dataset_20261202/data/Polymer" / rel
    try:
        for c in pipeline_components(load_json(p)):
            if c["name"] == "Shape From Shading Height":
                q = c["parameters"]
                return {k: float(q[f"{k} Channel Azimuth"]) for k in ("NE", "NW", "SE", "SW")}
    except Exception:
        return None
    return None


def run_demo1(gs: GridStack, sample, rs, det, azimuths: Optional[dict], afm_key: str, rep: Optional[dict]):
    """BSD vs AFM on one field; returns (result, full-field BSD height estimate or None)."""
    if not gs.has("bsd_NE", "bsd_NW", "bsd_SE", "bsd_SW", afm_key):
        return None, None
    f = sample.fields[gs.field]
    afm_ch = f.get(afm_key)
    reg_name = {"brass": f"{afm_key}->sem_frame"}.get(gs.material, f"{gs.field}:{afm_key}->sem_frame")
    r = rs.get(reg_name)
    T = np.array(r.transform_world)
    shift = lambda dx, dy: resample_to_frame(afm_ch.data, afm_ch.geometry, gs.geometry, gs.shape, translation_matrix(dx, dy) @ T)
    excl = np.zeros(gs.shape, bool)
    for ft in det.features:   # exclude large compact compositional anomalies from calibration (tested separately)
        if ft.feature_type == "dark compact region":
            excl |= det.labels[ft.layer] == ft.label
    # dilate by 1 µm so the bright rim / halo around the compact region is excluded from calibration as well
    excl = ndi.binary_dilation(excl, iterations=int(1.0 / gs.pixel_um)) if excl.any() else None
    q = {k: gs.layers[f"bsd_{k}"] for k in ("NE", "NW", "SE", "SW")}
    res = analyse_bsd_vs_afm(q, gs.layers[afm_key], gs.pixel_um, vendor_sfs=gs.layers.get("bsd_sfs_height"),
                             exclude_mask=excl, afm_shift_fn=shift, registration_sigma_um=r.sigma_um,
                             repeatability=rep, azimuths_deg=azimuths)
    # full-field BSD-derived relative height (geometry prior, κ averaged over folds)
    hmap = None
    gp = next((m for m in res.folds if m["model"] == "geometry_prior"), None)
    if gp and azimuths:
        kx = np.mean([fo["coefficients"]["kappa_x"][0] for fo in gp["folds"]])
        ky = np.mean([fo["coefficients"]["kappa_y"][0] for fo in gp["folds"]])
        sig = quadrant_signals(q)
        sp = 0.10 / gs.pixel_um
        rel = {k: smooth_nan(sig["relative_excess"][k], sp) for k in ("NE", "NW", "SE", "SW")}
        vx, vy = physical_slope_features(rel, azimuths)
        h = frankot_chellappa(np.nan_to_num(kx * vx), np.nan_to_num(ky * vy), gs.pixel_um)
        valid = np.isfinite(vx)
        yy, xx = np.indices(h.shape)
        A = np.stack([xx[valid], yy[valid], np.ones(valid.sum())], 1)
        c, *_ = np.linalg.lstsq(A, h[valid], rcond=None)
        hmap = h - (c[0] * xx + c[1] * yy + c[2])
        hmap[~valid] = np.nan
        res.notes.append(f"Full-field BSD height estimate: κx={kx:.3f}, κy={ky:.3f} (mean of folds); relative heights only.")
    return res, hmap


def retrospective_validation(measurements: list[dict], interps: dict, ctx: dict, afm_key: str) -> dict:
    """Hide AFM, predict the information an AFM scan would give, then reveal the AFM evidence that already exists.
    Clearly *retrospective* (existing data), not a new acquisition."""
    rows = []
    for m in measurements:
        if m.get("afm", {}).get("status") != "measured":
            continue
        m_h = dict(m)
        m_h["afm"] = {"status": "unavailable", "reason": "hidden for retrospective validation"}
        it_h = interpret(m_h, hidden=(afm_key,))
        acts = candidate_actions(m_h, it_h, ctx)
        afm_act = next(a for a in acts if a["instrument"] == "AFM")
        it_f = interps[m["feature_id"]]
        realized = binary_entropy(it_h["p_T"]) - binary_entropy(it_f["p_T"])
        rows.append({"feature_id": m["feature_id"], "feature_type": m["feature_type"],
                     "p_T_without_afm": it_h["p_T"], "p_T_with_afm": it_f["p_T"],
                     "predicted_eig_afm_bits": afm_act["eig_bits"], "realized_entropy_reduction_T_bits": realized,
                     "hypothesis_without_afm": it_h["best_hypothesis"], "hypothesis_with_afm": it_f["best_hypothesis"],
                     "hypothesis_changed": it_h["best_hypothesis"] != it_f["best_hypothesis"],
                     "afm_rank_without_afm": [a["instrument"] for a in acts].index("AFM") + 1,
                     "bsd_predicted_dh_um": (m.get("bsd_height_estimate") or {}).get("height_difference_um"),
                     "afm_measured_dh_um": m["afm"]["height_difference_um"]})
    out = {"label": "RETROSPECTIVE validation using AFM data already in the dataset — not a newly acquired measurement",
           "n_features": len(rows), "rows": rows}
    if len(rows) >= 5:
        p = np.array([r["predicted_eig_afm_bits"] for r in rows])
        q = np.array([r["realized_entropy_reduction_T_bits"] for r in rows])
        out["spearman_predicted_vs_realized"] = float(stats.spearmanr(p, q).statistic)
        out["mean_predicted_eig_bits"] = float(p.mean())
        out["mean_realized_reduction_bits"] = float(q.mean())
        top = np.argsort(-p)[: max(3, len(p) // 5)]
        out["top_quintile_mean_realized_bits"] = float(q[top].mean())
        out["fraction_hypothesis_changed"] = float(np.mean([r["hypothesis_changed"] for r in rows]))
        bp = [(r["bsd_predicted_dh_um"], r["afm_measured_dh_um"]) for r in rows if r["bsd_predicted_dh_um"] is not None]
        if len(bp) >= 5:
            b, a = np.array(bp).T
            sig = abs(a) > 3 * (ctx.get("afm_single_pass_noise_um") or 0)
            out["bsd_vs_afm_dh_sign_agreement_significant_features"] = float(np.mean(np.sign(b[sig]) == np.sign(a[sig]))) if sig.any() else None
            out["bsd_vs_afm_dh_spearman"] = float(stats.spearmanr(b, a).statistic)
            out["n_significant_afm_features"] = int(sig.sum())
    return out


def _roi_spectra(meas: list[dict], det, gs: GridStack, cube) -> None:
    """Attach an EDS element screen (feature vs surround) to features resolvable on the EDS grid."""
    from .multimodal.eds import roi_element_screen
    T = gs.extras.get("eds_transform")
    Tinv = np.linalg.inv(T) if T is not None else None
    cal = (gs.extras.get("eds_calibration") or {}).get("correction")
    byid = {f.feature_id: f for f in det.features}
    for m in meas:
        if m.get("eds_resolution_status") not in ("resolved", "partially_resolved") or m["area_um2"] < 1.0:
            continue
        f = byid[m["feature_id"]]
        mask = (det.labels[f.layer] == f.label).astype(float)
        on_eds = resample_to_frame(mask, gs.geometry, cube.geometry, transform=Tinv, order=1)
        inside = np.nan_to_num(on_eds) > 0.5
        if inside.sum() < 2:
            continue
        d1 = ndi.binary_dilation(inside, iterations=1)
        ring = ndi.binary_dilation(d1, iterations=2) & ~d1 & np.isfinite(on_eds)
        scr = roi_element_screen(cube.counts, cube.energy_eV, inside, ring, cal)
        m["eds_roi_screen"] = scr
        if scr.get("status") == "ok":
            cand = {k: v for k, v in scr["lines"].items() if not v["overlap_warning"] and k not in ("C_Ka", "N_Ka")}
            kmax = max(cand, key=lambda k: cand[k]["z"])
            m["contrasts"]["eds_roi_spectrum"] = {
                "status": "measured", "z": float(cand[kmax]["z"]), "difference": float(cand[kmax]["difference_per_1e6"]),
                "units": "net counts per 10⁶ (largest excess line: " + kmax + ")", "registration_sigma_um":
                gs.reg_sigma_um.get("eds_total_counts"), "registration_status": gs.reg_status.get("eds_total_counts"),
                "line": kmax, "note": "C Kα/N Kα excluded (low-energy window unreliable); overlapped lines excluded"}


def _context(material: str, sample, gs: GridStack, rs) -> dict:
    ctx = {"ref_pixel_um": gs.pixel_um}
    if material == "brass":
        ctx.update(_afm_context(sample, "main", "afm_trace", "afm_retrace"))
        nat = gs.extras.get("eds_native", {})
        ctx["eds_calibration"] = gs.extras.get("eds_calibration")
        ctx["xray_range_um"] = kanaya_okayama_um(**MATERIAL_XRAY["brass"])
        if nat:
            ctx["eds_pixel_fraction_sigma_median"] = float(np.nanmedian(nat["Cu_fraction_L_sigma"]))
            ps = sample.provider_metadata.get("point_spectrum", {}).get("meta", {}).get("per_spectrum_metadata", {})
            rate = float(ps["outputRate"][0][0]) if ps.get("outputRate") else None
            line_frac = float(np.nansum(nat["Cu_La"] + nat["Zn_La"]) / np.nansum(nat["total_counts"]))
            ctx["eds_line_fraction_of_counts"] = line_frac
            if rate:
                N = ASSUMPTIONS["eds_point_live_time_s"] * rate * line_frac
                ctx["eds_point_sigma"] = float(np.sqrt(0.73 * 0.27 / N))
                ctx["eds_point_cost_s"] = ASSUMPTIONS["eds_point_live_time_s"]
                ctx["eds_cost_source"] = f"planned {ASSUMPTIONS['eds_point_live_time_s']:.0f} s live time; output rate {rate:.0f} cps from point-spectrum metadata"
    elif material == "polymer":
        fld = gs.field
        ctx.update(_afm_context(sample, fld, "afm_trace", "afm_retrace"))
        ctx["eds_informative"] = False
        ctx["eds_uninformative_reason"] = ("EDS sum spectrum dominated by Si substrate (1.73 keV); PS and LDPE are both "
                                           "C/H → EDS cannot discriminate the domain identity")
    else:
        if gs.field == "field60":
            ctx.update(_afm_context(sample, "field20", "afm_topography", None))
        ctx["xray_range_um"] = kanaya_okayama_um(**MATERIAL_XRAY["superconducting_wire"])
    return ctx


# --------------------------------------------------------------------------------------------- main
def run_material(material: str, raw=DEFAULT_RAW, out_root: Path = OUT, fast: bool = False, verbose: bool = True,
                 make_figures: bool = True) -> dict:
    t0 = time.time()
    log = lambda *a: verbose and print(f"[{material} {time.time() - t0:6.1f}s]", *a, flush=True)
    out = out_root / material
    out.mkdir(parents=True, exist_ok=True)
    sample = load_sample(material, raw)
    log("loaded", {k: len(v.channels) for k, v in sample.fields.items()}, "warnings:", len(sample.warnings))
    rs = register_sample(sample, fast=fast)
    reg = rs.to_dict()
    dump(reg, out / "registration.json")
    log("registered:", {k: v.status for k, v in rs.results.items()})
    stacks = build_stacks(sample, rs)
    results = {"material": material, "display_name": sample.display_name, "fields": {}, "warnings": sample.warnings}
    all_meas, all_interp, all_recs, demo1_all, det_summ, retro_all, ctx_all = [], {}, [], {}, {}, {}, {}
    arrays = {}
    for fname, gs in stacks.items():
        det = discover(gs, stability=not fast)
        log(f"{fname}: {len(det.features)} features")
        ctx = _context(material, sample, gs, rs)
        # Demo 1
        d1 = None
        afm_key = next((k for k in ("afm_trace", "afm_topography") if k in gs.layers), None)
        if afm_key and gs.has("bsd_NE"):
            az = _bsd_azimuths(sample) if material == "brass" else _polymer_azimuths(sample, fname)
            d1, hmap = run_demo1(gs, sample, rs, det, az, afm_key, ctx.get("afm_repeatability"))
            if d1 is not None:
                demo1_all[fname] = d1.to_dict()
                demo1_all[fname]["azimuths_from_pipeline"] = az
                # scale correction for BSD-derived heights from the drift-free local-relief comparison (positive by construction check)
                sc = d1.height_validation.get("local_relief_highpass_3um_all", {}).get("ols_slope_truth_on_pred")
                ctx["bsd_height_scale_correction"] = float(sc) if sc is not None and np.isfinite(sc) and sc > 0 else 1.0
                if hmap is not None:
                    gs.add("bsd_height_estimate", hmap, "µm (relative, algorithmic)", 0.0, "algorithmic estimate",
                           "BSD geometry-prior slopes, Frankot–Chellappa", gs.pixel_um)
                dump(demo1_all[fname], out / f"demo1_bsd_vs_afm_{fname}.json")
                log(f"{fname}: Demo1 height r(all)={d1.height_validation['all_valid'].get('pearson'):.3f}, local relief r(matrix)={d1.height_validation['local_relief_highpass_3um_excluding_mask'].get('pearson'):.3f}")
                arrays.update({f"{fname}__demo1__{k}": np.asarray(v, np.float32) for k, v in d1.maps.items()
                               if isinstance(v, np.ndarray) and v.dtype != bool})
                arrays[f"{fname}__demo1__rect"] = np.array(d1.rect)
        # AFM surface statistics (whole scan, as stored, plane-levelled where appropriate)
        afm_stats = {}
        if afm_key:
            src = sample.fields["field20" if material == "superconducting_wire" else fname].get(afm_key)
            if src is not None:
                afm_stats = {"layer": afm_key, "source": src.source, "units": src.units,
                             "leveling": "as stored (instrument 1st-order detrend where 'processed'); no further filtering",
                             "stats": height_stats(src.data, px_x=abs(src.geometry.pixel_x_um), px_y=abs(src.geometry.pixel_y_um))}
        # measurements → interpretation → recommendations
        meas = measure_all(det, gs, ctx)
        hts = [abs(m["afm"]["height_difference_um"]) for m in meas if m.get("afm", {}).get("status") == "measured"]
        if hts:
            ctx["typical_feature_height_um"] = float(np.median(hts))
        if material == "brass":
            means = det.summary.get("eds_phase_model", {}).get("means")
            if means:
                ctx["reference_composition_effect"] = float(abs(means[1][0] - means[0][0]))
        if material == "brass" and sample.fields["main"].eds_cube is not None:
            _roi_spectra(meas, det, gs, sample.fields["main"].eds_cube)
        interps = {m["feature_id"]: interpret(m) for m in meas}
        recs = recommend(meas, interps, ctx)
        if afm_key and any(m.get("afm", {}).get("status") == "measured" for m in meas):
            retro_all[fname] = retrospective_validation(meas, interps, ctx, afm_key)
        all_meas += meas
        all_interp.update(interps)
        all_recs += recs
        det_summ[fname] = det.summary
        ctx_all[fname] = {k: v for k, v in ctx.items() if not isinstance(v, np.ndarray)}
        results["fields"][fname] = {
            "reference": gs.ref_key, "geometry": gs.geometry.to_dict(), "layers": gs.provenance(),
            "n_features": len(det.features), "feature_type_counts": pd.Series([f.feature_type for f in det.features]).value_counts().to_dict(),
            "detection_summary": det.summary, "detection_config": CONFIGS.get({"brass": "brass", "polymer": f"polymer_{fname}"}.get(material, f"wire_{fname}")),
            "afm_surface_statistics": afm_stats, "demo1_available": d1 is not None, "notes": gs.notes}
        # arrays for dashboard (float32, compressed)
        for k, v in gs.layers.items():
            arrays[f"{fname}__layer__{k}"] = v.astype(np.float32)
        for k, v in det.labels.items():
            arrays[f"{fname}__labels__{k}"] = v.astype(np.int32)
        for k, v in det.maps.items():
            arrays[f"{fname}__map__{k}"] = np.asarray(v, np.float32)
        if gs.extras.get("eds_native"):
            for k, v in gs.extras["eds_native"].items():
                arrays[f"{fname}__edsnative__{k}"] = np.asarray(v, np.float32)
        arrays[f"{fname}__geometry"] = np.array([gs.geometry.x_start, gs.geometry.x_end, gs.geometry.y_start, gs.geometry.y_end])
    # global ranking across fields
    all_recs.sort(key=lambda r: -r["priority_score"])
    for i, r in enumerate(all_recs, 1):
        r["rank"] = i
    # ---- outputs
    layers_all = sorted({k for m in all_meas for k in m.get("contrasts", {})})
    pd.DataFrame([flatten_for_csv(m, layers_all) for m in all_meas]).to_csv(out / "features.csv", index=False)
    dump([{**m, "interpretation": all_interp[m["feature_id"]]} for m in all_meas], out / "features.json")
    rec_cols = ["rank", "feature_id", "field", "feature_type", "x_um", "y_um", "priority_score", "recommended_action",
                "instrument", "uncertainty_targeted", "expected_information_gain_bits", "expected_entropy_after_bits",
                "interpretation_entropy_bits", "evidence_quality", "detection_confidence", "best_hypothesis", "reason",
                "would_support_if", "would_contradict_if", "estimated_cost_s", "cost_source", "eig_basis", "limitations"]
    pd.DataFrame(all_recs)[rec_cols].to_csv(out / "recommendations.csv", index=False)
    dump(all_recs, out / "recommendations.json")
    dump(retro_all, out / "retrospective_validation.json")
    U = unc.build(material, next(iter(ctx_all.values()), {}), reg, all_meas, all_interp, demo1_all, det_summ)
    dump(U, out / "uncertainty.json")
    np.savez_compressed(out / "arrays.npz", **arrays)
    params = {"detection_configs": CONFIGS, "evidence_model": EVIDENCE_MODEL, "priority_weights": WEIGHTS,
              "relevance_prior": RELEVANCE, "acquisition_assumptions": ASSUMPTIONS, "context": ctx_all,
              "registration_thresholds": "see src/registration/core.py (RELIABLE_* constants)",
              "fast_mode": fast}
    dump(params, out / "processing_parameters.json")
    dump(software_versions(), out / "software_versions.json")
    results.update({"n_features_total": len(all_meas), "n_recommendations": len(all_recs),
                    "top_recommendations": [{k: r[k] for k in ("rank", "feature_id", "field", "priority_score",
                                                               "recommended_action", "expected_information_gain_bits", "reason")}
                                            for r in all_recs[:10]],
                    "registration_status": {k: v.status for k, v in rs.results.items()},
                    "demo1_fields": list(demo1_all), "retrospective_validation": {k: {kk: vv for kk, vv in v.items() if kk != "rows"}
                                                                                    for k, v in retro_all.items()},
                    "runtime_s": time.time() - t0, "raw_root": str(raw)})
    dump(results, out / "summary.json")
    log(f"done: {len(all_meas)} features, outputs in {out}")
    if make_figures:
        try:
            from .reporting.figures import make_all
            make_all(material, out)
            log("figures written")
        except Exception as e:  # figures are optional; failure is reported
            log(f"FIGURE GENERATION FAILED: {type(e).__name__}: {e}")
    return results
