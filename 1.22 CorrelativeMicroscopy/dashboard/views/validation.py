import json

import pandas as pd
import streamlit as st

from data import OUT


def render():
    st.title("Validation — registration audit & information-gain calibration")
    v = OUT / "validation"
    if not v.exists():
        st.warning("Run `python run.py --validate` to generate the validation outputs.")
        return
    st.subheader("Registration decisions (every material / modality pair)")
    st.caption("ACCEPTED = strong peak, independent confirmation, stable; ACCEPTED_WITH_LIMITATIONS = usable only for the listed "
               "analyses; REJECTED = no validated alignment after recovery attempts (never used for pixel-level comparison, "
               "never interpreted as conflicting evidence).")
    rows = []
    for m in ("brass", "polymer", "superconducting_wire"):
        p = v / f"registration_audit_{m}.json"
        if not p.exists():
            continue
        for a in json.load(open(p, encoding="utf-8")):
            off = a.get("consensus_offset_um")
            rows.append({"material": m, "pair": a["pair"], "decision": a["decision"],
                         "offset (µm)": None if not off else f"({off[0]:.2f}, {off[1]:.2f})",
                         "σ (µm)": a.get("consensus_sigma_um"), "tolerance (µm)": a.get("tolerance_um"),
                         "methods OK": ", ".join(x["family"] for x in a["methods"] if x["status"] == "ok"),
                         "allowed uses": "; ".join(a["allowed_uses"]), "reasons": "; ".join(a["reasons"]),
                         "recovery action": a.get("recommended_recovery_action", ""),
                         "pipeline": a.get("pipeline_consistency", "")})
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df, hide_index=True, width="stretch")
        c = df["decision"].value_counts()
        k = st.columns(3)
        for col, d in zip(k, ("ACCEPTED", "ACCEPTED_WITH_LIMITATIONS", "REJECTED")):
            col.metric(d.replace("_", " ").title(), int(c.get(d, 0)))
    md = v / "registration_audit.md"
    if md.exists():
        with st.expander("Full registration report (methods, metrics, recovery attempts)"):
            st.markdown(md.read_text(encoding="utf-8"))

    st.subheader("Information gain: ranking and calibration (retrospective)")
    st.caption("Hidden modality withheld → prediction from other modalities (training folds only) → reveal. Retrospective "
               "with existing data, not prospective. Calibration claimed only where coverage and MACE pass and n ≥ 30 from ≥ 3 folds.")
    p = v / "eig_calibration.json"
    if p.exists():
        R = json.load(open(p, encoding="utf-8"))
        t = []
        for e in R["experiments"]:
            rk, ca = e.get("ranking", {}), e.get("calibration", {})
            t.append({"material": e["material"], "field": e["field"], "target": e["target"], "hidden": e["hidden_modality"],
                      "predictors": e["predictor_set"], "n held-out": e.get("n_heldout", e.get("n", 0)),
                      "Spearman": rk.get("spearman"), "Spearman CI95": rk.get("spearman_ci95"),
                      "MACE (bits)": ca.get("MACE_bits"), "coverage 68%": ca.get("coverage_68"),
                      "coverage 95%": ca.get("coverage_95"), "status": e["status"],
                      "verdict": e.get("calibration_verdict", e.get("reason", "")),
                      "heuristic EIG Spearman": (e.get("heuristic_eig_baseline") or {}).get("spearman")})
        st.dataframe(pd.DataFrame(t), hide_index=True, width="stretch")
        if (v / "eig_calibration.png").exists():
            st.image(str(v / "eig_calibration.png"))
    q = v / "recommendation_quantities.csv"
    if q.exists():
        with st.expander("Separated recommendation quantities (priority ≠ information gain ≠ confidence ≠ uncertainty ≠ cost)"):
            st.dataframe(pd.read_csv(q).head(200), hide_index=True, width="stretch")
