"""Verify that every quantitative claim made in README.md / JUDGING_GUIDE.md / VALIDATION_AND_LIMITATIONS.md is
traceable to an output file in this repository.  Each claim = (document text, claimed value, tolerance, source file,
extractor).  Writes outputs/validation/claims_traceability.md and exits non-zero if any claim fails.

Run:  python scripts/verify_claims.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / "outputs"


def J(rel):
    return json.load(open(O / rel, encoding="utf-8"))


def demo1(m, f):
    return J(f"{m}/demo1_bsd_vs_afm_{f}.json")


def gp(m, f):
    return next(x for x in demo1(m, f)["folds"] if x["model"] == "geometry_prior")["pooled_out_of_fold"]


def feat(m, fid):
    return next(x for x in J(f"{m}/features.json") if x["feature_id"] == fid)


def reg(m, k):
    return J(f"{m}/registration.json")["results"][k]


def audit(m, pair_prefix):
    return next(a for a in J(f"validation/registration_audit_{m}.json") if a["pair"].startswith(pair_prefix))


def cal(m, f, pset_prefix, tgt="surface"):
    return next(e for e in J("validation/eig_calibration.json")["experiments"]
                if e["material"] == m and e["field"] == f and e["predictor_set"].startswith(pset_prefix) and e["target"].startswith(tgt))


def retro(m, f):
    return J(f"{m}/retrospective_validation.json")[f]


def pspec():
    return json.load(open(ROOT / "data/raw/FusionScope_Hackathon_Brass_Dataset_20261202/data/Brass/EDS/eds_point_spectrum_counts.json",
                          encoding="utf-8"))


def _point_sem():
    m = pspec()["static_metadata"]
    ox, oy = reg("brass", "eds->sem_frame")["world_offset_um"]   # EDS-frame → SEM-frame (assumes shared EDS stage frame)
    return m["scanXstart"] + m["scanW"] / 2 - ox, m["scanYstart"] + m["scanH"] / 2 - oy


def point_distance():
    x, y = _point_sem()
    f = feat("brass", "BR-D-022")
    return float(np.hypot(x - f["centroid_x_um"], y - f["centroid_y_um"]))


def point_label():
    x, y = _point_sem()
    z = np.load(O / "brass/arrays.npz")
    g, lab = z["main__geometry"], z["main__labels__blobs_dark"]
    px = (g[1] - g[0]) / (lab.shape[1] - 1)
    return int(lab[int(round((y - g[2]) / px)), int(round((x - g[0]) / px))])


def planned_counts():
    """Equal counts N in inside & matrix spectra needed for z = 5 at the observed effect:
    σ(N) = k·√(2/N) with k fixed by the map ROI (σ_obs = k·√(1/Ni + 1/Nr))."""
    L = feat("brass", "BR-D-022")["eds_roi_screen"]
    o = L["lines"]["O_Ka"]
    k = (o["difference_per_1e6"] / o["z"]) / np.sqrt(1 / L["total_counts_inside"] + 1 / L["total_counts_surround"])
    return float(2 * (k / (o["difference_per_1e6"] / 5)) ** 2)


def decisions():
    return [a["decision"] for m in ("brass", "polymer", "superconducting_wire")
            for a in J(f"validation/registration_audit_{m}.json")]


CLAIMS = [
    # ---- data / inventory
    ("Inventory: 323 files", 323, 0, "inventory/dataset_inventory.csv", lambda: len(pd.read_csv(O / "inventory/dataset_inventory.csv"))),
    ("Features: brass 147", 147, 0, "brass/summary.json", lambda: J("brass/summary.json")["n_features_total"]),
    ("Features: polymer 287", 287, 0, "polymer/summary.json", lambda: J("polymer/summary.json")["n_features_total"]),
    ("Features: wire 587", 587, 0, "superconducting_wire/summary.json", lambda: J("superconducting_wire/summary.json")["n_features_total"]),
    # ---- registration
    ("Brass AFM offset x −10.57 µm", -10.57, 0.01, "brass/registration.json", lambda: reg("brass", "afm_trace->sem_frame")["world_offset_um"][0]),
    ("Brass AFM offset y +6.16 µm", 6.16, 0.01, "brass/registration.json", lambda: reg("brass", "afm_trace->sem_frame")["world_offset_um"][1]),
    ("Brass AFM peak NCC 0.73", 0.73, 0.01, "brass/registration.json", lambda: reg("brass", "afm_trace->sem_frame")["peak_ncc"]),
    ("Brass AFM σ ≈ 0.2 µm", 0.20, 0.01, "brass/registration.json", lambda: reg("brass", "afm_trace->sem_frame")["sigma_um"]),
    ("Brass AFM scale 1.016", 1.016, 0.001, "brass/registration.json", lambda: reg("brass", "afm_trace->sem_frame")["scale"]),
    ("Brass provider landmark discrepancy ≈2.2 µm", 2.24, 0.02, "brass/registration.json",
     lambda: reg("brass", "afm_trace->sem_frame")["comparison"]["difference_to_provider_um"]),
    ("Brass SE-reference cross-check 0.3 µm", 0.32, 0.01, "brass/registration.json",
     lambda: reg("brass", "afm_trace->sem_frame")["comparison"]["alt_reference_disagreement_um"]),
    ("Brass EDS stage error ≈4.4 µm", 4.36, 0.02, "brass/registration.json", lambda: reg("brass", "eds->sem_frame")["comparison"]["stage_coordinate_error_um"]),
    ("Wire '60 µm' AFM implied FOV ≈20 µm", 20.2, 0.1, "superconducting_wire/registration.json",
     lambda: reg("superconducting_wire", "field60:afm_labelled_60um->se60 (scale-corrected)")["comparison"]["implied_fov_um"]),
    ("Wire EDS-60 ↔ SE-60 NCC 0.56", 0.557, 0.005, "superconducting_wire/registration.json", lambda: reg("superconducting_wire", "field60:eds_Nb->se60")["peak_ncc"]),
    ("Wire '60 µm' AFM NCC at stated scale 0.09", 0.09, 0.005, "superconducting_wire/registration.json",
     lambda: reg("superconducting_wire", "field60:afm_labelled_60um->se60 (scale-corrected)")["comparison"]["ncc_at_stated_scale"]),
    ("Wire '60 µm' AFM ↔ 20 µm AFM NCC 0.94", 0.944, 0.005, "superconducting_wire/registration.json",
     lambda: reg("superconducting_wire", "afm_labelled_60um->afm20")["peak_ncc"]),
    ("Brass registered AFM covers 72 % of SE frame", 0.72, 0.01, "brass/arrays.npz",
     lambda: float(np.isfinite(np.load(O / "brass/arrays.npz")["main__layer__afm_trace"]).mean())),
    ("Wire EDS stage offset ≈1.6 µm", 1.60, 0.02, "superconducting_wire/registration.json",
     lambda: float(np.hypot(*reg("superconducting_wire", "field60:eds_Nb->se60")["world_offset_um"]))),
    ("Audit: 6 ACCEPTED", 6, 0, "validation/registration_audit_*.json", lambda: decisions().count("ACCEPTED")),
    ("Audit: 8 ACCEPTED_WITH_LIMITATIONS", 8, 0, "validation/registration_audit_*.json", lambda: decisions().count("ACCEPTED_WITH_LIMITATIONS")),
    ("Audit: 3 REJECTED", 3, 0, "validation/registration_audit_*.json", lambda: decisions().count("REJECTED")),
    ("Polymer SE↔BSD representation dependence ≈0.3 µm", 0.31, 0.01, "validation/registration_audit_polymer.json",
     lambda: audit("polymer", "fine: SE ↔ BSD")["sensitivity"]["representation_dependence_um"]),
    ("Brass AFM feature-method (SIFT) scale 1.003 rel. metadata", 1.003, 0.002, "validation/registration_audit_brass.json",
     lambda: next(m for m in audit("brass", "AFM trace → SEM frame (ref: BSD")["methods"] if m["family"] == "feature")["metrics"]["scale_relative_to_metadata"]),
    ("Calibration polymer fine strict R² 0.56", 0.56, 0.01, "validation/eig_calibration.json", lambda: cal("polymer", "fine", "strict")["predictive_skill"]["r2_vs_zero"]),
    ("Calibration brass strict Spearman 0.28", 0.28, 0.01, "validation/eig_calibration.json", lambda: cal("brass", "main", "strict")["ranking"]["spearman"]),
    ("Calibration brass strict MACE 1.03", 1.03, 0.01, "validation/eig_calibration.json", lambda: cal("brass", "main", "strict")["calibration"]["MACE_bits"]),
    ("Heuristic EIG baseline Spearman brass 0.19 (same metric)", 0.19, 0.01, "validation/eig_calibration.json",
     lambda: cal("brass", "main", "full")["heuristic_eig_baseline"]["spearman"]),
    ("Heuristic EIG baseline Spearman wire −0.22", -0.22, 0.01, "validation/eig_calibration.json",
     lambda: cal("superconducting_wire", "field60", "strict")["heuristic_eig_baseline"]["spearman"]),
    # ---- EDS calibration
    ("Brass EDS gain 1.0003", 1.0003, 0.0002, "brass/uncertainty.json", lambda: J("brass/uncertainty.json")["measurement_uncertainty"]["eds_energy_calibration"]["gain"]),
    ("Brass EDS offset +4.0 eV", 4.0, 0.1, "brass/uncertainty.json", lambda: J("brass/uncertainty.json")["measurement_uncertainty"]["eds_energy_calibration"]["offset_eV"]),
    ("Brass EDS residual 6.2 eV", 6.25, 0.05, "brass/uncertainty.json", lambda: J("brass/uncertainty.json")["measurement_uncertainty"]["eds_energy_calibration"]["residual_rms_eV"]),
    ("Brass EDS lines used 5", 5, 0, "brass/uncertainty.json", lambda: J("brass/uncertainty.json")["measurement_uncertainty"]["eds_energy_calibration"]["n_lines"]),
    ("Brass detector FWHM 124 eV", 124, 0, "brass/uncertainty.json", lambda: J("brass/uncertainty.json")["measurement_uncertainty"]["eds_fitted_resolution_fwhm_MnKa_eV"]),
    ("Brass phase ΔBIC ≈ −7250", -7249, 5, "brass/summary.json",
     lambda: (lambda s: s["bic_2_components"] - s["bic_1_component"])(J("brass/summary.json")["fields"]["main"]["detection_summary"]["eds_phase_model"])),
    ("Brass AFM single-pass noise 6.6 nm", 0.0066, 0.0001, "brass/uncertainty.json",
     lambda: J("brass/uncertainty.json")["measurement_uncertainty"]["afm_repeatability"]["single_pass_noise_estimate_um"]),
    # ---- Demo 1
    ("Brass matrix slope r 0.28 / 0.30", 0.28, 0.01, "brass/demo1_bsd_vs_afm_main.json", lambda: gp("brass", "main")["gx"]["pearson"]),
    ("Brass matrix slope r gy 0.30", 0.30, 0.01, "brass/demo1_bsd_vs_afm_main.json", lambda: gp("brass", "main")["gy"]["pearson"]),
    ("Brass held-out inclusion slope r 0.79", 0.79, 0.01, "brass/demo1_bsd_vs_afm_main.json", lambda: gp("brass", "main")["gx_excluded_region"]["pearson"]),
    ("Brass held-out inclusion slope r 0.82", 0.82, 0.01, "brass/demo1_bsd_vs_afm_main.json", lambda: gp("brass", "main")["gy_excluded_region"]["pearson"]),
    ("Brass height r 0.85 (all)", 0.85, 0.01, "brass/demo1_bsd_vs_afm_main.json", lambda: demo1("brass", "main")["height_validation"]["all_valid"]["pearson"]),
    ("Brass height RMSE 24 nm", 0.0242, 0.0005, "brass/demo1_bsd_vs_afm_main.json", lambda: demo1("brass", "main")["height_validation"]["all_valid"]["rmse"]),
    ("Brass matrix local relief r 0.60", 0.60, 0.01, "brass/demo1_bsd_vs_afm_main.json",
     lambda: demo1("brass", "main")["height_validation"]["local_relief_highpass_3um_excluding_mask"]["pearson"]),
    ("Brass vendor SfS r 0.62", 0.62, 0.01, "brass/demo1_bsd_vs_afm_main.json", lambda: demo1("brass", "main")["vendor_sfs_validation"]["absolute_um"]["pearson"]),
    ("Brass AFM/SfS slope 0.52", 0.52, 0.01, "brass/demo1_bsd_vs_afm_main.json",
     lambda: demo1("brass", "main")["vendor_sfs_validation"]["absolute_um"]["ols_slope_truth_on_pred"]),
    ("Brass agree fraction 13 %", 0.13, 0.01, "brass/demo1_bsd_vs_afm_main.json", lambda: demo1("brass", "main")["agreement_summary"]["fraction_agree"]),
    ("Polymer fine slope r 0.47", 0.47, 0.01, "polymer/demo1_bsd_vs_afm_fine.json", lambda: gp("polymer", "fine")["gx"]["pearson"]),
    ("Polymer fine height r 0.46", 0.46, 0.01, "polymer/demo1_bsd_vs_afm_fine.json", lambda: demo1("polymer", "fine")["height_validation"]["all_valid"]["pearson"]),
    ("Polymer broad height r 0.76", 0.76, 0.01, "polymer/demo1_bsd_vs_afm_broad.json", lambda: demo1("polymer", "broad")["height_validation"]["all_valid"]["pearson"]),
    ("Polymer fine AFM/SfS 0.80", 0.80, 0.01, "polymer/demo1_bsd_vs_afm_fine.json",
     lambda: demo1("polymer", "fine")["vendor_sfs_validation"]["absolute_um"]["ols_slope_truth_on_pred"]),
    ("Polymer broad AFM/SfS 0.39", 0.39, 0.01, "polymer/demo1_bsd_vs_afm_broad.json",
     lambda: demo1("polymer", "broad")["vendor_sfs_validation"]["absolute_um"]["ols_slope_truth_on_pred"]),
    # ---- Demo 2: inclusion
    ("Inclusion equivalent diameter 4.5 µm", 4.47, 0.01, "brass/features.json", lambda: feat("brass", "BR-D-022")["equivalent_diameter_um"]),
    ("Inclusion Δh −132 nm", -0.1319, 0.0005, "brass/features.json", lambda: feat("brass", "BR-D-022")["afm"]["height_difference_um"]),
    ("Inclusion Δh uncertainty 8 nm", 0.0080, 0.0005, "brass/features.json", lambda: feat("brass", "BR-D-022")["afm"]["height_difference_total_uncertainty_um"]),
    ("Inclusion O Kα excess z = 4.0", 3.98, 0.02, "brass/features.json", lambda: feat("brass", "BR-D-022")["eds_roi_screen"]["lines"]["O_Ka"]["z"]),
    ("Inclusion Si Kα z = 2.9", 2.88, 0.02, "brass/features.json", lambda: feat("brass", "BR-D-022")["eds_roi_screen"]["lines"]["Si_Ka"]["z"]),
    ("Inclusion counts/px inside 6248", 6248, 1, "brass/features.json", lambda: feat("brass", "BR-D-022")["eds_roi_screen"]["counts_per_pixel_inside"]),
    ("Surround counts/px 7372", 7372, 1, "brass/features.json", lambda: feat("brass", "BR-D-022")["eds_roi_screen"]["counts_per_pixel_surround"]),
    ("Inclusion EDS pixels 75 inside / 87 surround", 75, 0, "brass/features.json", lambda: feat("brass", "BR-D-022")["eds_roi_screen"]["n_pixels_inside"]),
    ("Inclusion total counts z −7.6", -7.6, 0.1, "brass/features.json", lambda: feat("brass", "BR-D-022")["contrasts"]["eds_total_counts"]["z"]),
    ("Brass X-ray range 0.95 µm", 0.95, 0.01, "brass/processing_parameters.json", lambda: J("brass/processing_parameters.json")["context"]["main"]["xray_range_um"]),
    ("Planned EDS point σ(Cu fraction) 0.00085", 0.000845, 0.00001, "brass/processing_parameters.json",
     lambda: J("brass/processing_parameters.json")["context"]["main"]["eds_point_sigma"]),
    ("Inclusion recommended EIG 0.29 bits", 0.29, 0.01, "brass/recommendations.json",
     lambda: next(r for r in J("brass/recommendations.json") if r["feature_id"] == "BR-D-022")["expected_information_gain_bits"]),
    ("Existing point spectrum live time 25 s", 25.0, 0.1, "raw point-spectrum sidecar", lambda: pspec()["per_spectrum_metadata"]["liveTime"][0][0]),
    ("Point-spectrum output rate 15,100 cps", 15103, 1, "raw point-spectrum sidecar", lambda: pspec()["per_spectrum_metadata"]["outputRate"][0][0]),
    ("Existing point spectrum ≈4.6 µm from inclusion centroid", 4.6, 0.05, "raw sidecar + brass/registration.json + features.json",
     point_distance),
    ("Existing point spectrum outside detected inclusion (label 0)", 0, 0, "brass/arrays.npz", point_label),
    ("O excess 827 per 1e6", 827, 1, "brass/features.json", lambda: feat("brass", "BR-D-022")["eds_roi_screen"]["lines"]["O_Ka"]["difference_per_1e6"]),
    ("O excess σ ≈ 208 per 1e6", 208, 1, "brass/features.json",
     lambda: (lambda L: L["difference_per_1e6"] / L["z"])(feat("brass", "BR-D-022")["eds_roi_screen"]["lines"]["O_Ka"])),
    ("ROI counts inside 4.7e5", 4.69e5, 0.01e5, "brass/features.json", lambda: feat("brass", "BR-D-022")["eds_roi_screen"]["total_counts_inside"]),
    ("ROI counts surround 6.4e5", 6.41e5, 0.01e5, "brass/features.json", lambda: feat("brass", "BR-D-022")["eds_roi_screen"]["total_counts_surround"]),
    ("Planning: counts per spectrum for z≥5 ≈ 9e5 (estimate)", 8.7e5, 0.3e5, "derived from brass/features.json", planned_counts),
    ("Planning: ≈60 s live time at 15,100 cps (estimate)", 58, 4, "derived", lambda: planned_counts() / pspec()["per_spectrum_metadata"]["outputRate"][0][0]),
    ("Inclusion: 15 % fewer X-ray counts", 0.152, 0.002, "brass/features.json",
     lambda: (lambda L: 1 - L["counts_per_pixel_inside"] / L["counts_per_pixel_surround"])(feat("brass", "BR-D-022")["eds_roi_screen"])),
    ("Vendor SfS over-states brass relief ≈1.9×", 1.92, 0.03, "brass/demo1_bsd_vs_afm_main.json",
     lambda: 1 / demo1("brass", "main")["vendor_sfs_validation"]["absolute_um"]["ols_slope_truth_on_pred"]),
    ("Calibration ranking Spearman range min 0.23", 0.23, 0.01, "validation/eig_calibration.json",
     lambda: min(e["ranking"]["spearman"] for e in J("validation/eig_calibration.json")["experiments"] if e.get("ranking"))),
    ("Calibration ranking Spearman range max 0.30", 0.30, 0.01, "validation/eig_calibration.json",
     lambda: max(e["ranking"]["spearman"] for e in J("validation/eig_calibration.json")["experiments"] if e.get("ranking"))),
    ("Registration pairs audited: 17", 17, 0, "validation/registration_audit_*.json", lambda: len(decisions())),
    ("README polymer fine slope gx 0.47", 0.47, 0.01, "polymer/demo1_bsd_vs_afm_fine.json", lambda: gp("polymer", "fine")["gx"]["pearson"]),
    ("README polymer fine slope gy 0.4", 0.4, 0.01, "polymer/demo1_bsd_vs_afm_fine.json", lambda: gp("polymer", "fine")["gy"]["pearson"]),
    ("README polymer fine height RMSE", 0.0098, 0.0006, "polymer/demo1_bsd_vs_afm_fine.json", lambda: demo1("polymer", "fine")["height_validation"]["all_valid"]["rmse"]),
    ("README polymer fine local relief r 0.56", 0.56, 0.01, "polymer/demo1_bsd_vs_afm_fine.json", lambda: demo1("polymer", "fine")["height_validation"]["local_relief_highpass_3um_excluding_mask"]["pearson"]),
    ("README polymer fine vendor r 0.57", 0.57, 0.01, "polymer/demo1_bsd_vs_afm_fine.json", lambda: demo1("polymer", "fine")["vendor_sfs_validation"]["absolute_um"]["pearson"]),
    ("README polymer fine agree fraction 0.18", 0.18, 0.01, "polymer/demo1_bsd_vs_afm_fine.json", lambda: demo1("polymer", "fine")["agreement_summary"]["fraction_agree"]),
    ("README polymer broad slope gx 0.53", 0.53, 0.01, "polymer/demo1_bsd_vs_afm_broad.json", lambda: gp("polymer", "broad")["gx"]["pearson"]),
    ("README polymer broad slope gy 0.43", 0.43, 0.01, "polymer/demo1_bsd_vs_afm_broad.json", lambda: gp("polymer", "broad")["gy"]["pearson"]),
    ("README polymer broad height RMSE", 0.0309, 0.0006, "polymer/demo1_bsd_vs_afm_broad.json", lambda: demo1("polymer", "broad")["height_validation"]["all_valid"]["rmse"]),
    ("README polymer broad local relief r 0.74", 0.74, 0.01, "polymer/demo1_bsd_vs_afm_broad.json", lambda: demo1("polymer", "broad")["height_validation"]["local_relief_highpass_3um_excluding_mask"]["pearson"]),
    ("README polymer broad vendor r 0.81", 0.81, 0.01, "polymer/demo1_bsd_vs_afm_broad.json", lambda: demo1("polymer", "broad")["vendor_sfs_validation"]["absolute_um"]["pearson"]),
    ("README polymer broad agree fraction 0.18", 0.18, 0.01, "polymer/demo1_bsd_vs_afm_broad.json", lambda: demo1("polymer", "broad")["agreement_summary"]["fraction_agree"]),
    ("README retro heuristic Spearman polymer broad −0.15", -0.15, 0.01, "polymer/retrospective_validation.json", lambda: retro("polymer", "broad")["spearman_predicted_vs_realized"]),
    # ---- Demo 3 heuristic retrospective
    ("Retro heuristic Spearman wire 0.91", 0.91, 0.01, "superconducting_wire/retrospective_validation.json",
     lambda: retro("superconducting_wire", "field60")["spearman_predicted_vs_realized"]),
    ("Retro heuristic Spearman polymer fine 0.50", 0.50, 0.01, "polymer/retrospective_validation.json", lambda: retro("polymer", "fine")["spearman_predicted_vs_realized"]),
    ("Retro heuristic Spearman brass 0.15", 0.15, 0.01, "brass/retrospective_validation.json", lambda: retro("brass", "main")["spearman_predicted_vs_realized"]),
    # ---- calibrated framework
    ("Calibration brass full Spearman 0.24", 0.24, 0.01, "validation/eig_calibration.json", lambda: cal("brass", "main", "full")["ranking"]["spearman"]),
    ("Calibration brass strict R² −0.09", -0.09, 0.01, "validation/eig_calibration.json", lambda: cal("brass", "main", "strict")["predictive_skill"]["r2_vs_zero"]),
    ("Calibration brass full R² 0.71", 0.71, 0.01, "validation/eig_calibration.json", lambda: cal("brass", "main", "full")["predictive_skill"]["r2_vs_zero"]),
    ("Calibration polymer fine strict Spearman 0.30", 0.30, 0.01, "validation/eig_calibration.json", lambda: cal("polymer", "fine", "strict")["ranking"]["spearman"]),
    ("Calibration polymer fine strict MACE 0.15", 0.153, 0.005, "validation/eig_calibration.json", lambda: cal("polymer", "fine", "strict")["calibration"]["MACE_bits"]),
    ("Calibration polymer fine strict coverage95 0.97", 0.97, 0.01, "validation/eig_calibration.json", lambda: cal("polymer", "fine", "strict")["calibration"]["coverage_95"]),
    ("Calibration polymer fine strict coverage68 0.81", 0.81, 0.01, "validation/eig_calibration.json", lambda: cal("polymer", "fine", "strict")["calibration"]["coverage_68"]),
    ("Calibration wire Spearman 0.23", 0.23, 0.01, "validation/eig_calibration.json", lambda: cal("superconducting_wire", "field60", "strict")["ranking"]["spearman"]),
    ("Calibration polymer fine strict n=79", 79, 0, "validation/eig_calibration.json", lambda: cal("polymer", "fine", "strict")["n_heldout"]),
    ("Calibration pooled n=216", 216, 0, "validation/eig_calibration.json", lambda: J("validation/eig_calibration.json")["pooled"]["T_strict"]["n"]),
    ("Calibration pooled Spearman 0.17", 0.17, 0.01, "validation/eig_calibration.json", lambda: J("validation/eig_calibration.json")["pooled"]["T_strict"]["spearman"]),
    ("Brass composition target: 12 usable features", 12, 0, "validation/eig_calibration.json",
     lambda: J("brass/summary.json")["n_features_total"] - sum(cal("brass", "main", "strict", "Cu")["excluded"].values())),
]

STATUS_CLAIMS = [
    ("Calibration polymer fine strict verdict", "calibrated within tolerance", "validation/eig_calibration.json",
     lambda: cal("polymer", "fine", "strict")["calibration_verdict"]),
    ("Polymer broad calibration not supported", "not statistically supported", "validation/eig_calibration.json",
     lambda: cal("polymer", "broad", "strict")["status"]),
    ("Brass composition calibration not supported", "not statistically supported", "validation/eig_calibration.json",
     lambda: cal("brass", "main", "strict", "Cu")["status"]),
    ("Inclusion engine verdict 'mixed'", "mixed", "brass/features.json", lambda: feat("brass", "BR-D-022")["interpretation"]["best_hypothesis"]),
    ("Inclusion: no significant line excess", "[]", "brass/features.json", lambda: str(feat("brass", "BR-D-022")["eds_roi_screen"]["significant_excess"])),
    ("Polymer EDS registration rejected (audit)", "REJECTED", "validation/registration_audit_polymer.json", lambda: audit("polymer", "fine: EDS")["decision"]),
    ("Polymer SE 15 kV registration rejected (audit)", "REJECTED", "validation/registration_audit_polymer.json", lambda: audit("polymer", "fine: SE 15")["decision"]),
    ("Wire overview EDS registration rejected (audit)", "REJECTED", "validation/registration_audit_superconducting_wire.json",
     lambda: audit("superconducting_wire", "overview")["decision"]),
]


def main():
    rows, bad = [], 0
    for text, claimed, tol, src, fn in CLAIMS:
        try:
            v = float(fn())
            ok = abs(v - claimed) <= tol + 1e-12
        except Exception as e:
            v, ok = f"ERROR {type(e).__name__}: {e}", False
        bad += not ok
        rows.append((text, claimed, v, tol, src, "OK" if ok else "MISMATCH"))
    for text, claimed, src, fn in STATUS_CLAIMS:
        try:
            v = fn()
            ok = v == claimed
        except Exception as e:
            v, ok = f"ERROR {e}", False
        bad += not ok
        rows.append((text, claimed, v, "exact", src, "OK" if ok else "MISMATCH"))
    L = ["# Claims traceability (generated by `python scripts/verify_claims.py`)", "",
         f"{len(rows)} quantitative/status claims checked against repository outputs; **{len(rows) - bad} OK, {bad} mismatches**.", "",
         "| Claim | Claimed | Value in output | Tolerance | Source (outputs/…) | Status |", "|---|---|---|---|---|---|"]
    for r in rows:
        v = r[2] if isinstance(r[2], str) else f"{r[2]:.6g}"
        L.append(f"| {r[0]} | {r[1]} | {v} | {r[3]} | `{r[4]}` | {r[5]} |")
    (O / "validation").mkdir(exist_ok=True)
    (O / "validation" / "claims_traceability.md").write_text("\n".join(L), encoding="utf-8")
    print(f"{len(rows) - bad}/{len(rows)} claims verified")
    for r in rows:
        if r[5] != "OK":
            print("MISMATCH:", r)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
