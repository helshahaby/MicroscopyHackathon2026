"""Cross-material evaluation built from saved per-material outputs (no re-tuning on any material)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

MATS = ["brass", "polymer", "superconducting_wire"]

GENERALISATION = [
    {"component": "Ingestion / metadata geometry", "generalises": "yes",
     "material_specific": "three sidecar schemas handled by one parser; per-material file lists"},
    {"component": "Registration engine (masked NCC, bootstrap, NMI)", "generalises": "yes",
     "material_specific": "choice of channel pairs and high-pass scale (1–5 µm) per field; scale refinement only adopted when two references agree"},
    {"component": "Blob detection (hysteresis robust-z + stability)", "generalises": "yes (algorithm)",
     "material_specific": "contrast channel (BSD sum / BSD composition / SE), z threshold 4–5, minimum area"},
    {"component": "Phase classification (GMM + posterior)", "generalises": "yes (algorithm)",
     "material_specific": "feature space: EDS line fractions (brass), FIRE mechanics (polymer), Cu/Nb/Sn maps (wire overview)"},
    {"component": "Sparse-count hot-spot test (Poisson, Bonferroni)", "generalises": "yes", "material_specific": "none (applied where >50 % of map pixels are zero)"},
    {"component": "BSD geometry-prior slope model (Demo 1)", "generalises": "yes where BSD+AFM exist",
     "material_specific": "detector azimuths read from each dataset's own stored pipeline; κ learned per field"},
    {"component": "EDS peak fitting / ROI screen", "generalises": "partly",
     "material_specific": "line groups per material; only brass has a spectral cube co-registered with SE"},
    {"component": "Evidence engine (C/T latent variables)", "generalises": "yes (framework)",
     "material_specific": "channel→latent weights per material (EVIDENCE_MODEL); C means 'chemistry' for brass/wire, 'phase/mechanics' for polymer"},
    {"component": "Recommendation engine (EIG + priority)", "generalises": "yes",
     "material_specific": "relevance prior table; reference effect sizes taken from each dataset's own measurements"},
]


def _load(out: Path, m: str, name: str):
    p = out / m / name
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def write_cross_material(out_root: Path) -> dict:
    out_root = Path(out_root)
    rows, detail = [], {}
    for m in MATS:
        S = _load(out_root, m, "summary.json")
        if S is None:
            rows.append({"material": m, "status": "not analysed"})
            continue
        R = _load(out_root, m, "registration.json")
        recs = _load(out_root, m, "recommendations.json") or []
        feats = pd.read_csv(out_root / m / "features.csv")
        regs = R["results"]
        n_rel = sum(v["status"] == "reliable" for v in regs.values())
        n_unc = sum(v["status"] == "uncertain" for v in regs.values())
        n_fail = sum(v["status"] == "failed" for v in regs.values())
        sig = [v.get("sigma_um") for v in regs.values() if v["status"] != "failed" and v.get("sigma_um") is not None]
        d1 = {}
        for f in S.get("demo1_fields", []):
            d = _load(out_root, m, f"demo1_bsd_vs_afm_{f}.json")
            gp = next((x for x in d["folds"] if x["model"] == "geometry_prior"), d["folds"][0])
            d1[f] = {"slope_gx_r": gp["pooled_out_of_fold"]["gx"].get("pearson"),
                     "slope_gy_r": gp["pooled_out_of_fold"]["gy"].get("pearson"),
                     "height_r_all": d["height_validation"]["all_valid"].get("pearson"),
                     "height_r_excl_mask": d["height_validation"]["all_valid_excluding_mask"].get("pearson"),
                     "vendor_sfs_height_r": (d.get("vendor_sfs_validation") or {}).get("absolute_um", {}).get("pearson"),
                     "vendor_scale_afm_per_sfs": (d.get("vendor_sfs_validation") or {}).get("absolute_um", {}).get("ols_slope_truth_on_pred"),
                     "agree_fraction": d["agreement_summary"]["fraction_agree"],
                     "empirical_azimuths": {k: round(v["empirical_compass_azimuth_deg"], 1) for k, v in d["azimuths"].items()},
                     "pipeline_azimuths": d.get("azimuths_from_pipeline")}
        retro = S.get("retrospective_validation", {})
        channels = sorted({L["layer"] for f in S["fields"].values() for L in f["layers"]})
        dc = feats["detection_confidence"].dropna()
        rows.append({
            "material": m, "display_name": S["display_name"], "fields": ", ".join(S["fields"]),
            "n_features": S["n_features_total"], "n_channels": len(channels),
            "median_equivalent_diameter_um": float(feats["equivalent_diameter_um"].median()),
            "registration_reliable/uncertain/failed": f"{n_rel}/{n_unc}/{n_fail}",
            "median_registration_sigma_um": float(np.median(sig)) if sig else None,
            "median_detection_confidence": float(dc.median()) if len(dc) else None,
            "fraction_features_with_afm": float((feats.get("afm_status") == "measured").mean()) if "afm_status" in feats else None,
            "demo1_height_r": "; ".join(f"{k}: {v['height_r_all']:.2f}" for k, v in d1.items()) or "n/a (no BSD)",
            "retrospective_spearman": "; ".join(f"{k}: {v.get('spearman_predicted_vs_realized'):.2f}" for k, v in retro.items()
                                                if v.get("spearman_predicted_vs_realized") is not None) or "n/a",
            "top_recommendation": recs[0]["recommended_action"] + f" @ {recs[0]['feature_id']}" if recs else "n/a",
        })
        detail[m] = {"channels": channels, "demo1": d1, "registration": {k: {"status": v["status"], "sigma_um": v.get("sigma_um")}
                                                                          for k, v in regs.items()},
                     "warnings": S.get("warnings", []), "retrospective": retro}
    limits = {
        "brass": ["Cu (Z=29) and Zn (Z=30) are nearly indistinguishable in BSD → phases only from EDS",
                  "AFM covers ~38 % of the SE/BSD frame; matrix-level BSD height is not recoverable (scratch scale ≈ registration σ)",
                  "EDS 0.45 µm pixels and ≈0.95 µm X-ray range limit sub-micron features"],
        "polymer": ["EDS cannot discriminate PS from LDPE (both C/H; Si substrate dominates)",
                    "FIRE stiffness/adhesion uncalibrated → relative mechanical classes only; domain identity is a hypothesis",
                    "EDS↔SE image registration failed; EDS used only at stage coordinates"],
        "superconducting_wire": ["No BSD → Demo 1 not applicable", "'60 µm' AFM scan size inconsistent with content → excluded",
                                 "Overview and fine field are separate experiments → never linked",
                                 "Overview 'Si' signal tracks the filament core; spectral origin (Si Kα vs artefact) unresolved without a cube of that field"],
    }
    res = {"table": rows, "detail": detail, "generalisation": GENERALISATION, "material_limitations": limits,
           "note": "All three materials processed by the same engine; material-specific parameters are listed and were "
                   "chosen from each dataset's own physics/metadata, not tuned against a held-out material. "
                   "Not all materials could be validated equally (see limitations)."}
    (out_root / "cross_material").mkdir(exist_ok=True)
    with open(out_root / "cross_material" / "cross_material_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str, ensure_ascii=False)
    pd.DataFrame(rows).to_csv(out_root / "cross_material" / "cross_material_table.csv", index=False)
    pd.DataFrame(GENERALISATION).to_csv(out_root / "cross_material" / "generalisation.csv", index=False)
    return res
