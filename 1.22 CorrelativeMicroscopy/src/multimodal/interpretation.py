"""Evidence-based multimodal interpretation (structured engine; text is generated *from* the numbers).

Latent questions per feature
  C — does the *material* (composition, or phase/mechanics where chemistry is not measurable) differ from the surround?
  T — does the *topography* differ from the surround?
Hypotheses: compositional-only (C∧¬T), topographic-only (¬C∧T), mixed (C∧T), no significant contrast (¬C∧¬T).

Evidence model (heuristic, documented; NOT a calibrated probability model)
  Each measured channel k with contrast z-score z_k contributes a log-odds  LLR_k = w_k · clip(|z_k| − z0, −2, 4)
  to the latent variable it informs (z0 = 3).  Weights w_k encode channel specificity and down-weight channels that
  respond to both C and T or duplicate another channel (to avoid double counting).
  Channels that are unavailable, outside the field, or below their spatial resolution contribute **zero**
  (missing evidence is never counted as contradictory evidence).
  p(C) = σ(Σ LLR_C), p(T) = σ(Σ LLR_T), independent → hypothesis probabilities and entropy (bits, max 2).
Conflicts: within one latent variable, a channel with LLR ≥ +1 and another with LLR ≤ −1.  A conflict is labelled
  "possibly registration-limited" when either channel's registration σ exceeds half the feature's equivalent radius.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

Z0 = 3.0
LLR_CLIP = (-2.0, 4.0)

EVIDENCE_MODEL = {
    "brass": {
        "C": [("eds_Cu_fraction_L", 1.0, "EDS Cu Lα/(Cu Lα+Zn Lα) line fraction (own peak fit) — Cu:Zn ratio only"),
              ("eds_Cu_fraction_K", 0.5, "EDS Cu Kα/(Cu Kα+Zn Kα) line fraction (partly redundant with L) — Cu:Zn ratio only"),
              ("eds_roi_spectrum", 1.0, "EDS ROI spectrum vs surround: largest excess among screened non-matrix lines"),
              ("eds_CuZn_Ka_sum", 0.8, "EDS Cu Kα + Zn Kα net intensity (content of the brass matrix elements)"),
              ("bsd_composition", 0.3, "BSD composition reconstruction (Z contrast; Cu/Zn nearly indistinguishable; edge-sensitive)"),
              ("eds_total_counts", 0.2, "EDS total X-ray counts (partly redundant with Cu+Zn sum; shadowing-sensitive)")],
        "T": [("afm_trace", 1.0, "AFM topography (trace)"),
              ("bsd_height_estimate", 0.5, "BSD-derived relative height (geometry-prior model, AFM-calibrated)"),
              ("se", 0.3, "SE intensity (edge/topography and material sensitive)")],
    },
    "polymer": {
        "C": [("fire_adhesion", 0.8, "FIRE adhesion (uncalibrated, relative mechanical contrast)"),
              ("fire_stiffness", 0.6, "FIRE stiffness (uncalibrated, relative mechanical contrast)"),
              ("bsd_composition", 0.5, "BSD composition reconstruction")],
        "T": [("afm_trace", 1.0, "AFM topography (trace)"),
              ("fire_topography", 0.4, "FIRE-mode topography (second AFM pass; partly redundant)"),
              ("bsd_height_estimate", 0.5, "BSD-derived relative height (geometry-prior model, AFM-calibrated)"),
              ("se", 0.3, "SE intensity")],
    },
    "superconducting_wire": {
        "C": [("eds_Nb", 1.0, "EDS Nb map (instrument-normalised intensity)"),
              ("eds_Cu", 0.7, "EDS Cu map"), ("eds_Sn", 0.7, "EDS Sn map"), ("eds_Ta", 0.3, "EDS Ta map (sparse)"),
              ("afm_phase", 0.3, "AFM phase (mechanical/adhesive contrast — not chemistry)"),
              ("eds_O", 0.3, "EDS O map"), ("eds_Si", 0.3, "EDS Si map"), ("eds_Al", 0.3, "EDS Al map")],
        "T": [("afm_topography", 1.0, "AFM topography (20 µm field)"), ("se", 0.3, "SE intensity")],
    },
}

# A ratio can stay constant while the material changes (e.g. a non-brass inclusion keeps no Cu:Zn signature), so an
# unchanged ratio is not evidence *against* a material difference: ratio channels contribute positive evidence only.
RATIO_CHANNELS = {"eds_Cu_fraction_L", "eds_Cu_fraction_K"}

UNINFORMATIVE = {"polymer": {"eds_total_counts": "Si-substrate-dominated EDS; PS and LDPE are both C/H, so EDS cannot discriminate them",
                             "eds_Si": "Si-substrate signal; not polymer chemistry"}}


def _sig(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _H(ps) -> float:
    return float(-sum(p * math.log2(p) for p in ps if p > 1e-12))


def binary_entropy(p: float) -> float:
    return _H([p, 1 - p])


def channel_llr(c: dict, weight: float, resolution_ok: bool = True, positive_only: bool = False) -> tuple[float, str]:
    """``positive_only``: a measured *absence* of contrast is not trusted (ratio channels; features smaller than the
    channel's physical resolution) — a detected difference is still evidence."""
    if not c or c.get("status") != "measured":
        return 0.0, (c or {}).get("status", "unavailable")
    if not resolution_ok:
        return 0.0, "below_resolution"
    z = c.get("z")
    if z is None or not np.isfinite(z):
        return 0.0, "undefined"
    llr = float(weight * np.clip(abs(z) - Z0, *LLR_CLIP))
    return (max(llr, 0.0) if positive_only else llr), "measured"


def interpret(meas: dict, extra_evidence: Optional[dict] = None, hidden: tuple = ()) -> dict:
    """Combine channel evidence for one feature.  ``hidden`` lists layer keys treated as not acquired
    (used for retrospective validation)."""
    model = EVIDENCE_MODEL.get(meas["material"], {"C": [], "T": []})
    eds_res = meas.get("eds_resolution_status", "resolved")
    eds_ok = eds_res != "below_eds_resolution"
    eds_partial = eds_res == "partially_resolved"
    req = 0.5 * meas.get("equivalent_diameter_um", 0.0) / 2
    out = {"feature_id": meas["feature_id"], "evidence": {"C": [], "T": []}, "conflicts": [], "missing": []}
    sums = {}
    for lat in ("C", "T"):
        tot = 0.0
        for key, w, desc in model[lat]:
            c = meas.get("contrasts", {}).get(key)
            if key in hidden:
                c = {"status": "not_acquired (hidden for retrospective validation)"}
            ok = eds_ok if key.startswith("eds_") else True
            pos_only = key in RATIO_CHANNELS or (key.startswith("eds_") and eds_partial)
            llr, st = channel_llr(c, w, ok, pos_only)
            item = {"channel": key, "description": desc, "weight": w, "status": st, "llr": llr,
                    "positive_evidence_only": pos_only}
            if st == "measured":
                item.update(z=c["z"], difference=c["difference"], units=c.get("units", ""),
                            registration_sigma_um=c.get("registration_sigma_um"))
            else:
                if key in meas.get("contrasts", {}) or key in hidden:
                    out["missing"].append({"latent": lat, "channel": key, "reason": st})
            out["evidence"][lat].append(item)
            tot += llr
        sums[lat] = tot
        pos = [e for e in out["evidence"][lat] if e["llr"] >= 1.0]
        neg = [e for e in out["evidence"][lat] if e["llr"] <= -1.0]
        for a in pos:
            for b in neg:
                reg_lim = any((e.get("registration_sigma_um") or 0) > req for e in (a, b) if e.get("registration_sigma_um") is not None
                              and np.isfinite(e.get("registration_sigma_um")))
                out["conflicts"].append({"latent": lat, "supports": a["channel"], "contradicts": b["channel"],
                                         "z_supports": a.get("z"), "z_contradicts": b.get("z"),
                                         "classification": "possibly registration-limited" if reg_lim else "genuine channel disagreement"})
    for k, why in UNINFORMATIVE.get(meas["material"], {}).items():
        if k in meas.get("contrasts", {}):
            out["missing"].append({"latent": "C", "channel": k, "reason": f"non-informative: {why}"})
    pC, pT = _sig(sums["C"]), _sig(sums["T"])
    hyp = {"compositional_only": pC * (1 - pT), "topographic_only": (1 - pC) * pT, "mixed": pC * pT,
           "no_significant_contrast": (1 - pC) * (1 - pT)}
    H = _H(hyp.values())
    best = max(hyp, key=hyp.get)
    out.update(llr_C=sums["C"], llr_T=sums["T"], p_C=pC, p_T=pT, hypotheses=hyp, best_hypothesis=best,
               entropy_bits=H, interpretation_confidence=1 - H / 2.0,
               n_channels_C=sum(e["status"] == "measured" for e in out["evidence"]["C"]),
               n_channels_T=sum(e["status"] == "measured" for e in out["evidence"]["T"]))
    out["evidence_quality"] = _evidence_quality(out)
    out["narrative"] = narrative(meas, out)
    return out


def _evidence_quality(it: dict) -> float:
    """0–1: share of the evidence model that was actually measured, weighted, minus conflicts."""
    tot_w = sum(e["weight"] for lat in ("C", "T") for e in it["evidence"][lat])
    got_w = sum(e["weight"] for lat in ("C", "T") for e in it["evidence"][lat] if e["status"] == "measured")
    q = got_w / tot_w if tot_w else 0.0
    return float(max(q - 0.15 * len([c for c in it["conflicts"] if c["classification"].startswith("genuine")]), 0.0))


# ------------------------------------------------------------------------------------------------ narrative
def _fmt(v, nd=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return f"{v:.{nd}g}"


def narrative(meas: dict, it: dict) -> dict:
    c = meas.get("contrasts", {})
    fid = meas["feature_id"]
    geo = (f"[measured] {fid} ({meas['feature_type']}) at ({meas['centroid_x_um']:.2f}, {meas['centroid_y_um']:.2f}) µm "
           f"stage coordinates; area {_fmt(meas['area_um2'])} µm², equivalent diameter {_fmt(meas['equivalent_diameter_um'])} µm, "
           f"aspect ratio {_fmt(meas['aspect_ratio'])}, circularity {_fmt(meas['circularity'])}"
           + (" (touches field border: lower bounds)" if meas.get("touches_border") else "") + ".")
    lines = {"geometry": geo}
    se = c.get("se", {})
    lines["SEM"] = (f"[measured] SE intensity differs from the surround by {_fmt(se['difference'])} a.u. (z = {_fmt(se['z'], 2)})."
                    if se.get("status") == "measured" else "SE not available for this feature.")
    bc = c.get("bsd_composition", {})
    bs = c.get("bsd_sum", {})
    if bc.get("status") == "measured" or bs.get("status") == "measured":
        lines["BSD"] = ("[measured] BSD " + ", ".join(
            f"{n}: Δ = {_fmt(x['difference'])} (z = {_fmt(x['z'], 2)})" for n, x in (("sum", bs), ("composition", bc))
            if x.get("status") == "measured") + ".")
        dq = {q: c.get(f"bsd_{q}", {}) for q in ("NE", "NW", "SE", "SW")}
        if all(v.get("status") == "measured" for v in dq.values()):
            zs = {q: v["z"] for q, v in dq.items()}
            spread = max(zs.values()) - min(zs.values())
            lines["BSD"] += (f" Quadrant z-scores NE {zs['NE']:.1f}, NW {zs['NW']:.1f}, SE {zs['SE']:.1f}, SW {zs['SW']:.1f}; "
                             + ("strong quadrant asymmetry → directional (topographic) contribution likely."
                                if spread > 4 else "quadrants respond similarly → contrast is not dominated by surface tilt."))
    else:
        lines["BSD"] = "BSD not available for this feature."
    eds_items = [e for e in it["evidence"]["C"] if e["channel"].startswith("eds_")]
    if any(e["status"] == "measured" for e in eds_items):
        parts = [f"{e['channel'].replace('eds_', '')}: Δ = {_fmt(e['difference'])} (z = {_fmt(e['z'], 2)})"
                 for e in eds_items if e["status"] == "measured"]
        res = meas.get("eds_resolution_status", "")
        scr = meas.get("eds_roi_screen") or {}
        roi_txt = ""
        if scr.get("status") == "ok":
            weak = [f"{k.split('_')[0]} (z={v['z']:.1f})" for k, v in scr["lines"].items()
                    if 3 <= v["z"] < 5 and not v["overlap_warning"] and k not in ("C_Ka", "N_Ka")]
            roi_txt = (f" ROI spectrum ({scr['counts_per_pixel_inside']:.0f} vs {scr['counts_per_pixel_surround']:.0f} counts/px): "
                       + ("significant excess of " + ", ".join(scr["significant_excess"]) if scr["significant_excess"]
                          else "no screened line in significant excess (z≥5)")
                       + (f"; weak sub-threshold indications: {', '.join(weak)}" if weak else "") + ".")
        lines["EDS"] = (f"[measured] EDS contrast vs surround — " + "; ".join(parts) + "." + roi_txt
                        + (f" Resolution status: {res} (X-ray range ≈ {_fmt(meas.get('eds_xray_range_um'), 2)} µm)." if res else "")
                        + (" Line fractions are intensity ratios, not concentrations." if meas["material"] == "brass" else ""))
    elif eds_items:
        lines["EDS"] = "EDS: " + "; ".join(f"{e['channel']} {e['status']}" for e in eds_items) + "."
    else:
        lines["EDS"] = "EDS not part of the evidence model for this field."
    a = meas.get("afm", {})
    if a.get("status") == "measured":
        lines["AFM"] = (f"[measured] AFM height relative to surround {1000 * a['height_difference_um']:+.1f} nm "
                        f"± {1000 * a['height_difference_total_uncertainty_um']:.1f} nm (incl. registration "
                        f"{1000 * a['registration_induced_sd_um']:.1f} nm); local Sq (plane removed) "
                        f"{_fmt(1000 * a['local_Sq_um_plane_removed'] if a.get('local_Sq_um_plane_removed') is not None else None)} nm.")
    else:
        lines["AFM"] = f"AFM: unavailable ({a.get('reason', 'not acquired')})."
        be = meas.get("bsd_height_estimate", {})
        if be.get("status") == "algorithmic estimate":
            lines["AFM"] += (f" [algorithmic estimate] BSD-derived relative height difference "
                             f"{1000 * be['height_difference_um']:+.1f} nm (unvalidated at this location).")
    hyp = it["hypotheses"]
    names = {"compositional_only": "primarily compositional/material contrast", "topographic_only": "primarily topographic contrast",
             "mixed": "both material and topographic contributions", "no_significant_contrast": "no significant contrast"}
    lines["interpretation"] = (f"[hypothesis] Most supported: {names[it['best_hypothesis']]} "
                               f"(heuristic weights: " + ", ".join(f"{names[k].split(' ')[1] if k != 'mixed' else 'mixed'} "
                                                                    f"{v:.2f}" for k, v in hyp.items())
                               + f"; entropy {it['entropy_bits']:.2f} bits). Candidate identity: {meas['candidate_interpretation']}.")
    sup = [f"{e['channel']} (z={_fmt(e['z'], 2)})" for lat in ("C", "T") for e in it["evidence"][lat] if e["llr"] >= 1]
    con = [f"{e['channel']} (z={_fmt(e['z'], 2)})" for lat in ("C", "T") for e in it["evidence"][lat] if e["llr"] <= -1]
    lines["supporting"] = ", ".join(sup) or "none above threshold"
    lines["contradicting"] = ", ".join(con) or "none"
    lines["missing"] = ", ".join(f"{m['channel']} ({m['reason']})" for m in it["missing"]) or "none"
    lines["conflicts"] = "; ".join(f"{x['latent']}: {x['supports']} vs {x['contradicts']} → {x['classification']}"
                                   for x in it["conflicts"]) or "none"
    lines["uncertainty"] = (f"Detection reproducibility {_fmt(meas.get('detection_confidence'), 2)} (fraction of perturbed "
                            f"segmentations with IoU>0.5), area CV {_fmt(meas.get('area_cv'), 2)}; interpretation confidence "
                            f"{it['interpretation_confidence']:.2f} (heuristic, not a probability).")
    return lines
