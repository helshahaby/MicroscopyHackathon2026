"""AI-guided measurement recommendations (Demo 3 engine).

The system *recommends* measurements to the operator; it does not control the microscope.

Expected information gain (EIG)
-------------------------------
For an action that measures latent variable X ∈ {C, T} with current belief p = P(X), the measurement is modelled as a
binary symmetric channel with accuracy a = Φ(d′/2) (equal-variance signal detection), where d′ = expected effect
size / measurement noise for the planned acquisition.  Then
    EIG = H(p) − [P(y=+)·H(p⁺) + P(y=−)·H(p⁻)]     (bits, ≤ 1)
Because C and T are modelled as independent, this is also the expected reduction of the 4-hypothesis entropy.
Segmentation/registration actions reduce a Gaussian variance: EIG = ½·log2(σ²_before/σ²_after).

Every input of d′ is either measured from the dataset or an explicitly documented assumption (``ASSUMPTIONS``).
Costs come from acquisition metadata where recorded; otherwise they are reported as unknown and not used.

Priority score (heuristic, 0–1, not a probability)
-------------------------------------------------
score = Σ wᵢ·xᵢ / Σ wᵢ over normalised components (weights in ``WEIGHTS``); cost enters as a penalty only when known.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.stats import norm

from ..multimodal.interpretation import binary_entropy

WEIGHTS = {"expected_information_gain": 0.30, "evidence_conflict": 0.15, "scientific_relevance": 0.15,
           "compositional_heterogeneity": 0.10, "topographic_anomaly": 0.10, "boundary_complexity": 0.05,
           "detection_uncertainty": 0.05, "registration_uncertainty": 0.05, "cost_penalty": 0.05}

SECONDARY_WEIGHT = 0.5   # actions on segmentation/registration uncertainty (not on the C/T hypotheses)

RELEVANCE = {  # documented scientific-relevance prior by descriptive feature type
    "dark compact region": 1.0, "compositional phase boundary": 0.9, "large-scale contrast boundary": 0.9,
    "dark SE region": 0.9, "Ta-signal hot spot": 0.7, "compositional phase domain": 0.6,
    "dark domain (BSD composition)": 0.6, "bright extended region": 0.6, "architectural region": 0.5,
    "Nb-rich filament region": 0.4, "dark small blob": 0.4, "bright small blob": 0.3,
    "dark linear feature": 0.2, "bright linear feature": 0.2,
}

ASSUMPTIONS = {
    "eds_point_live_time_s": 60.0,
    "eds_point_output_rate_cps": None,   # filled from metadata when available
    "eds_line_fraction_of_counts": None, # filled from data (net line counts / total counts)
    "afm_roi_size_um": 5.0,
    "sem_highres_magnification_gain": 2.0,
    "note": "Planned acquisition parameters are choices of the operator, stated explicitly; detector rates and noise "
            "levels are taken from the dataset metadata/measurements when available.",
}


def accuracy_from_dprime(d: float) -> float:
    return float(norm.cdf(max(d, 0.0) / 2.0))


def eig_binary(p: float, a: float) -> float:
    p = min(max(p, 1e-9), 1 - 1e-9)
    py = p * a + (1 - p) * (1 - a)
    pn = 1 - py
    pp = p * a / py if py > 0 else p
    pm = p * (1 - a) / pn if pn > 0 else p
    return float(binary_entropy(p) - (py * binary_entropy(pp) + pn * binary_entropy(pm)))


def _supports_contradicts(lat: str, meas: dict) -> tuple[str, str]:
    if lat == "C":
        return ("a significant compositional/material difference between the feature and its surround (|z| ≥ 3)",
                "no difference beyond noise (|z| < 1) — contrast would then be attributed to topography or artefact")
    return ("a height difference beyond the AFM noise and registration uncertainty (|Δh| ≥ 3σ)",
            "a flat surface (|Δh| < σ) — contrast would then be attributed to composition or detector effects")


def candidate_actions(meas: dict, it: dict, ctx: dict) -> list[dict]:
    """Enumerate operator actions with EIG, cost and rationale for one feature."""
    acts = []
    eq = max(meas.get("equivalent_diameter_um", 0.0), 1e-3)
    pC, pT = it["p_C"], it["p_T"]
    mat = meas["material"]

    # --- EDS on the feature (informs C)
    if ctx.get("eds_informative", True):
        R = meas.get("eds_xray_range_um", ctx.get("xray_range_um", 1.0)) or 1.0
        frac_inside = min(1.0, (eq / R) ** 2)
        eff = ctx.get("reference_composition_effect")     # e.g. brass phase difference in line fraction
        sig = ctx.get("eds_point_sigma")                   # Poisson σ of that quantity for the planned acquisition
        if eff is not None and sig:
            d = eff * frac_inside / sig
            basis = (f"d′ = {eff:.3g} (reference effect, measured phase contrast) × {frac_inside:.2f} (feature/X-ray-range area "
                     f"fraction, R = {R:.2f} µm) / {sig:.3g} (Poisson σ for {ASSUMPTIONS['eds_point_live_time_s']:.0f} s live time)")
        else:
            d = 3.0 * frac_inside
            basis = f"d′ = 3 × {frac_inside:.2f} (no reference effect size available — transparent heuristic)"
        a = accuracy_from_dprime(d)
        acts.append({"action": "EDS point spectrum / high-dwell EDS map on the feature", "instrument": "EDS",
                     "latent": "C", "d_prime": d, "accuracy": a, "eig_bits": eig_binary(pC, a), "basis": basis,
                     "cost_s": ctx.get("eds_point_cost_s"), "cost_source": ctx.get("eds_cost_source", "unknown"),
                     "limitation": ("feature smaller than X-ray generation volume: signal mixes with surround"
                                    if frac_inside < 1 else "intensity ratios, not concentrations, without standards")})
    else:
        acts.append({"action": "EDS on the feature", "instrument": "EDS", "latent": "C", "d_prime": 0.0, "accuracy": 0.5,
                     "eig_bits": 0.0, "basis": ctx.get("eds_uninformative_reason", "EDS not informative for this material"),
                     "cost_s": None, "cost_source": "n/a", "limitation": "cannot discriminate the hypotheses"})

    # --- AFM topography (informs T)
    afm_measured = meas.get("afm", {}).get("status") == "measured"
    noise = ctx.get("afm_single_pass_noise_um")
    exp_h = None
    src = ""
    be = meas.get("bsd_height_estimate", {})
    if afm_measured:
        exp_h = abs(meas["afm"]["height_difference_um"])
        src = "already measured by AFM (repeat would only refine)"
    elif be.get("status") == "algorithmic estimate":
        exp_h = abs(be["height_difference_um"]) * ctx.get("bsd_height_scale_correction", 1.0)
        src = "BSD-derived height estimate (Demo 1 model, AFM-calibrated)"
    elif ctx.get("typical_feature_height_um"):
        exp_h = ctx["typical_feature_height_um"]
        src = "median |Δh| of AFM-measured features in this dataset (empirical prior)"
    if noise:
        n_eff = max(meas.get("area_um2", 0) / max(ctx.get("afm_pixel_um", 0.05), 1e-3) ** 2, 1)
        sig_h = math.sqrt(noise ** 2 / n_eff + noise ** 2)  # mean-height noise + surround/levelling floor
        d = (exp_h or 0.0) / sig_h if exp_h is not None else 1.0
        basis = (f"d′ = {exp_h if exp_h is not None else float('nan'):.3g} µm expected |Δh| ({src}) / {sig_h:.3g} µm "
                 f"(AFM repeatability from trace/retrace)")
    else:
        d = 2.0
        basis = "AFM noise unknown for this dataset — heuristic d′ = 2"
    a = accuracy_from_dprime(d)
    eig = eig_binary(pT, a) * (0.3 if afm_measured else 1.0)
    lines = int(ASSUMPTIONS["afm_roi_size_um"] / max(ctx.get("afm_pixel_um", 0.05), 1e-3))
    cost = lines / ctx["afm_line_rate_hz"] if ctx.get("afm_line_rate_hz") else None
    acts.append({"action": ("Repeat AFM topography at higher sampling over the feature" if afm_measured
                            else f"AFM topography scan ({ASSUMPTIONS['afm_roi_size_um']:.0f} µm ROI) over the feature"),
                 "instrument": "AFM", "latent": "T", "d_prime": d, "accuracy": a, "eig_bits": eig, "basis": basis,
                 "cost_s": cost, "cost_source": "AFM line rate from metadata × planned lines" if cost else "unknown",
                 "limitation": "tip half-angle 35°: walls steeper than ~55° are not resolved"})

    # --- Higher-resolution SEM/BSD (segmentation uncertainty)
    cv = meas.get("area_cv")
    cv = 0.2 if cv is None or not np.isfinite(cv) else max(cv, 0.01)
    g = ASSUMPTIONS["sem_highres_magnification_gain"]
    small = eq < 10 * ctx.get("ref_pixel_um", 0.03)
    det = meas.get("detection_confidence")
    det_unc = 0.5 if det is None or not np.isfinite(det) else 1 - det
    # ½·log2(g²) bits on boundary position, scaled by how uncertain the segmentation actually is, and by
    # SECONDARY_WEIGHT because boundary position does not by itself discriminate the C/T hypotheses.
    eig_seg = SECONDARY_WEIGHT * 0.5 * math.log2(g ** 2) * min(1.0, cv / 0.3) * (0.5 + 0.5 * det_unc) * (1.0 if small else 0.7)
    acts.append({"action": f"Higher-resolution SEM/BSD image ({g:.0f}× magnification) of the feature", "instrument": "SEM/BSD",
                 "latent": "segmentation", "d_prime": None, "accuracy": None, "eig_bits": float(min(eig_seg, 1.0)),
                 "basis": f"{SECONDARY_WEIGHT}·½·log2({g:.0f}²) bits on boundary position, scaled by area CV {cv:.2f} and detection uncertainty {det_unc:.2f}"
                          + (" (feature < 10 px across)" if small else ""),
                 "cost_s": None, "cost_source": "unknown (SEM dwell time not recorded)",
                 "limitation": "does not resolve composition vs topography by itself"})

    # --- Phase-boundary line scan
    if "boundary" in meas["feature_type"] and not ctx.get("eds_informative", True):
        acts.append({"action": "AFM topography + FIRE mechanical line/area scan across the boundary", "instrument": "AFM/FIRE",
                     "latent": "C", "d_prime": None, "accuracy": None,
                     "eig_bits": float(binary_entropy(min(max(meas.get('classification_confidence') or 0.5, 0.5), 0.999))),
                     "basis": "entropy of the current boundary classification (1 − GMM posterior); EDS is not informative here",
                     "cost_s": None, "cost_source": "unknown",
                     "limitation": "FIRE is uncalibrated: relative mechanical contrast only, not chemical identity"})
    elif "boundary" in meas["feature_type"]:
        acts.append({"action": "EDS line scan perpendicular to the boundary", "instrument": "EDS", "latent": "C",
                     "d_prime": None, "accuracy": None, "eig_bits": float(binary_entropy(min(max(meas.get('classification_confidence') or 0.5, 0.5), 0.999))),
                     "basis": "entropy of the current boundary classification (1 − GMM posterior)",
                     "cost_s": None, "cost_source": "unknown", "limitation": "X-ray range limits boundary sharpness to ~R"})

    # --- Registration-limited
    reg = max([v.get("registration_sigma_um") or 0 for v in meas.get("contrasts", {}).values()
               if isinstance(v, dict) and v.get("registration_sigma_um") is not None and np.isfinite(v.get("registration_sigma_um"))] + [0])
    if reg > 0.25 * eq:
        acts.append({"action": "Re-acquire with shared fiducials / overlapping fields to reduce registration error",
                     "instrument": "SEM+AFM/EDS", "latent": "registration", "d_prime": None, "accuracy": None,
                     "eig_bits": float(SECONDARY_WEIGHT * min(0.5 * math.log2(1 + (reg / (0.25 * eq)) ** 2), 1.0)),
                     "basis": f"registration σ {reg:.2f} µm vs feature radius {eq / 2:.2f} µm",
                     "cost_s": None, "cost_source": "unknown", "limitation": "requires new acquisition"})
    for x in acts:
        x["supports_hypothesis_if"], x["contradicts_if"] = (_supports_contradicts(x["latent"], meas)
                                                            if x["latent"] in ("C", "T") else
                                                            ("a sharper, reproducible boundary/position", "unchanged ambiguity"))
    acts.sort(key=lambda x: -x["eig_bits"])
    return acts


def priority(meas: dict, it: dict, acts: list[dict], ctx: dict) -> dict:
    eig = acts[0]["eig_bits"] if acts else 0.0
    gen = [c for c in it["conflicts"] if c["classification"].startswith("genuine")]
    conflict = min(1.0, len(gen) * 0.5 + 0.25 * (len(it["conflicts"]) - len(gen)))
    zc = max([abs(e.get("z") or 0) for e in it["evidence"]["C"] if e["status"] == "measured"] + [0])
    topo = 0.0
    a = meas.get("afm", {})
    if a.get("status") == "measured" and a.get("height_difference_total_uncertainty_um"):
        topo = min(1.0, abs(a["height_difference_um"]) / (5 * a["height_difference_total_uncertainty_um"] + 1e-12))
    elif meas.get("bsd_height_estimate", {}).get("status") == "algorithmic estimate" and ctx.get("afm_single_pass_noise_um"):
        topo = 0.5 * min(1.0, abs(meas["bsd_height_estimate"]["height_difference_um"]) / (5 * ctx["afm_single_pass_noise_um"]))
    circ = meas.get("circularity")
    bc = 0.0 if circ is None or not np.isfinite(circ) else 1 - circ
    det = meas.get("detection_confidence")
    du = 0.3 if det is None or not np.isfinite(det) else 1 - det
    eq = max(meas.get("equivalent_diameter_um", 1e-3), 1e-3)
    regs = [v.get("registration_sigma_um") for v in meas.get("contrasts", {}).values()
            if isinstance(v, dict) and v.get("registration_sigma_um") is not None and np.isfinite(v.get("registration_sigma_um"))]
    ru = min(1.0, (max(regs) if regs else 0) / (0.5 * eq))
    cost = acts[0].get("cost_s") if acts else None
    cp = min(1.0, cost / 3600.0) if cost else 0.0
    comps = {"expected_information_gain": min(eig, 1.0), "evidence_conflict": conflict,
             "scientific_relevance": RELEVANCE.get(meas["feature_type"], 0.4),
             "compositional_heterogeneity": min(1.0, zc / 10.0), "topographic_anomaly": topo,
             "boundary_complexity": bc, "detection_uncertainty": du, "registration_uncertainty": ru,
             "cost_penalty": cp}
    pos = {k: WEIGHTS[k] * v for k, v in comps.items() if k != "cost_penalty"}
    raw = sum(pos.values()) - WEIGHTS["cost_penalty"] * cp
    score = max(0.0, min(1.0, raw / sum(w for k, w in WEIGHTS.items() if k != "cost_penalty")))
    return {"priority_score": score, "components": comps,
            "weighted_contributions": {**pos, "cost_penalty": -WEIGHTS["cost_penalty"] * cp},
            "cost_known": cost is not None}


def recommend(measurements: list[dict], interpretations: dict, ctx: dict, top_k: Optional[int] = None) -> list[dict]:
    recs = []
    for m in measurements:
        it = interpretations[m["feature_id"]]
        acts = candidate_actions(m, it, ctx)
        pr = priority(m, it, acts, ctx)
        best = acts[0]
        lat = best["latent"]
        reason = []
        if pr["components"]["evidence_conflict"] > 0:
            reason.append("channels disagree (" + "; ".join(f"{c['supports']} vs {c['contradicts']}" for c in it["conflicts"][:2]) + ")")
        if it["entropy_bits"] > 1.0:
            reason.append(f"hypotheses remain open (entropy {it['entropy_bits']:.2f} bits)")
        if m.get("afm", {}).get("status") != "measured":
            reason.append("no AFM height at this location")
        if pr["components"]["scientific_relevance"] >= 0.8:
            reason.append(f"high-relevance feature type ({m['feature_type']})")
        if pr["components"]["detection_uncertainty"] > 0.4:
            reason.append("segmentation not reproducible under perturbation")
        if not reason:
            reason.append("largest expected information gain among available actions")
        recs.append({
            "feature_id": m["feature_id"], "material": m["material"], "field": m["field"],
            "feature_type": m["feature_type"], "x_um": m["centroid_x_um"], "y_um": m["centroid_y_um"],
            "col_px": m["centroid_col_px"], "row_px": m["centroid_row_px"],
            "priority_score": pr["priority_score"], "score_breakdown": pr["weighted_contributions"],
            "score_components": pr["components"],
            "reason": "; ".join(reason),
            "supporting_channels": [e["channel"] for l2 in ("C", "T") for e in it["evidence"][l2] if e["llr"] >= 1],
            "conflicting_evidence": it["conflicts"], "missing_evidence": it["missing"],
            "recommended_action": best["action"], "instrument": best["instrument"],
            "uncertainty_targeted": {"C": "material/composition (C)", "T": "topography (T)"}.get(lat, lat),
            "expected_information_gain_bits": best["eig_bits"], "eig_basis": best["basis"],
            "expected_entropy_after_bits": max(it["entropy_bits"] - best["eig_bits"], 0.0),
            "would_support_if": best["supports_hypothesis_if"], "would_contradict_if": best["contradicts_if"],
            "estimated_cost_s": best.get("cost_s"), "cost_source": best.get("cost_source"),
            "alternatives": acts[1:], "best_hypothesis": it["best_hypothesis"], "hypotheses": it["hypotheses"],
            "interpretation_entropy_bits": it["entropy_bits"], "evidence_quality": it["evidence_quality"],
            "detection_confidence": m.get("detection_confidence"),
            "decision_explanation": _decision_text(best, acts[1:], it),
            "limitations": best["limitation"] + "; priority score is a ranking heuristic, not a probability.",
        })
    recs.sort(key=lambda r: -r["priority_score"])
    for i, r in enumerate(recs, 1):
        r["rank"] = i
    return recs[:top_k] if top_k else recs


def _decision_text(best: dict, alts: list[dict], it: dict) -> str:
    q = {"C": "whether the material/composition differs from the surround",
         "T": "whether the feature is raised or recessed relative to the surround",
         "segmentation": "where the feature boundary actually lies",
         "registration": "whether cross-channel disagreement is real or caused by misalignment"}.get(best["latent"], "")
    s = (f"'{best['action']}' is expected to remove {best['eig_bits']:.2f} bits of uncertainty about {q}, "
         f"versus ")
    s += ", ".join(f"{a['eig_bits']:.2f} bits for '{a['action']}'" for a in alts[:2]) if alts else "no alternative"
    s += f". Current most-supported hypothesis: {it['best_hypothesis'].replace('_', ' ')}."
    return s
