import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data import SEQ, SLOT, arr, extent, fmt, heat, jload, select_material
from src.recommendations import engine


def render():
    st.title("Demo 3 — What should I measure next?")
    st.markdown("Candidates are ranked by a **transparent, documented** priority heuristic built on expected information "
                "gain. The researcher stays in control: adjust the weights, inspect the evidence, export the plan.")
    m = select_material()
    if not m:
        return
    feats = {f["feature_id"]: f for f in (jload(m, "features.json") or [])}
    recs0 = jload(m, "recommendations.json") or []
    params = jload(m, "processing_parameters.json") or {}
    S = jload(m, "summary.json")
    fields = list(S["fields"])
    field = st.sidebar.selectbox("Field", ["all"] + fields)

    with st.sidebar.expander("Priority weights (live re-ranking)"):
        W = {k: st.slider(k.replace("_", " "), 0.0, 0.5, float(v), 0.01) for k, v in engine.WEIGHTS.items()}
    changed = any(abs(W[k] - engine.WEIGHTS[k]) > 1e-9 for k in W)
    recs = recs0
    if changed:
        old = dict(engine.WEIGHTS)
        engine.WEIGHTS.update(W)
        try:
            out = []
            for r in recs0:
                fm = feats[r["feature_id"]]
                ctx = params.get("context", {}).get(fm["field"], {})
                acts = engine.candidate_actions(fm, fm["interpretation"], ctx)
                pr = engine.priority(fm, fm["interpretation"], acts, ctx)
                out.append({**r, "priority_score": pr["priority_score"], "score_breakdown": pr["weighted_contributions"]})
            out.sort(key=lambda r: -r["priority_score"])
            for i, r in enumerate(out, 1):
                r["rank"] = i
            recs = out
        finally:
            engine.WEIGHTS.clear(); engine.WEIGHTS.update(old)
        st.sidebar.success("Re-ranked with custom weights (not saved).")
    if field != "all":
        recs = [r for r in recs if r["field"] == field]

    top_n = st.slider("Show top N candidates", 5, min(100, max(len(recs), 5)), min(15, max(len(recs), 5)))
    top = recs[:top_n]

    # A. candidate map
    fmap = field if field != "all" else fields[0]
    ext = extent(m, fmap)
    fig = heat(arr(m, f"{fmap}__layer__se"), ext, title=f"Candidate map — {fmap}", height=520)
    pts = [r for r in top if r["field"] == fmap]
    fig.add_trace(go.Scatter(x=[r["x_um"] for r in pts], y=[r["y_um"] for r in pts], mode="markers+text",
                             text=[str(r["rank"]) for r in pts], textposition="top center",
                             textfont=dict(color="#191919", size=11),
                             marker=dict(size=[10 + 18 * r["priority_score"] for r in pts], color=[r["priority_score"] for r in pts],
                                         colorscale=SEQ, cmin=0, cmax=1, line=dict(color="#191919", width=1),
                                         colorbar=dict(title="priority", x=1.08)),
                             customdata=[[r["feature_id"], r["recommended_action"]] for r in pts],
                             hovertemplate="#%{text} %{customdata[0]}<br>%{customdata[1]}<extra></extra>", name="candidates"))
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(fig, width="stretch")
    # B. ranked list
    with c2:
        st.markdown("**Ranked candidates**")
        tab = pd.DataFrame([{"#": r["rank"], "feature": r["feature_id"], "priority": round(r["priority_score"], 3),
                             "uncertainty (bits)": round(r["interpretation_entropy_bits"], 2),
                             "evidence quality": round(r["evidence_quality"], 2), "next": r["instrument"],
                             "why": r["reason"][:90]} for r in top])
        st.dataframe(tab, hide_index=True, width="stretch", height=480)

    r = st.selectbox("Inspect candidate", top, format_func=lambda r: f"#{r['rank']} {r['feature_id']} — {r['recommended_action']}")
    fm = feats[r["feature_id"]]
    it = fm["interpretation"]
    st.subheader(f"#{r['rank']} {r['feature_id']} — {r['feature_type']}")
    k = st.columns(4)
    k[0].metric("Priority (heuristic)", f"{r['priority_score']:.2f}")
    k[1].metric("Expected info gain", f"{r['expected_information_gain_bits']:.2f} bits")
    k[2].metric("Uncertainty now → after", f"{r['interpretation_entropy_bits']:.2f} → {r['expected_entropy_after_bits']:.2f} bits")
    k[3].metric("Detection reproducibility", fmt(r.get("detection_confidence"), 2))

    # score breakdown
    br = r["score_breakdown"]
    fb = go.Figure(go.Bar(x=list(br.values()), y=[x.replace("_", " ") for x in br], orientation="h",
                          marker_color=[SLOT[1] if v < 0 else SLOT[0] for v in br.values()],
                          text=[f"{v:+.3f}" for v in br.values()], textposition="outside"))
    fb.update_layout(height=300, margin=dict(l=10, r=40, t=30, b=10), title="Score breakdown (weighted contributions)")
    d1, d2 = st.columns([2, 3])
    d1.plotly_chart(fb, width="stretch")
    with d2:
        st.markdown("**D. Recommended next action**")
        st.markdown(f"- **{r['recommended_action']}** ({r['instrument']}) at **({r['x_um']:.2f}, {r['y_um']:.2f}) µm** (stage)")
        st.markdown(f"- Reason: {r['reason']}")
        st.markdown(f"- Uncertainty targeted: {r['uncertainty_targeted']}; EIG basis: {r['eig_basis']}")
        st.markdown(f"- Would **support** the current hypothesis if: {r['would_support_if']}")
        st.markdown(f"- Would **contradict** it if: {r['would_contradict_if']}")
        st.markdown(f"- Estimated time: {fmt(r['estimated_cost_s'])} s ({r['cost_source']})")
        st.markdown(f"- Limitations: {r['limitations']}")
    st.markdown("**C. Scientific evidence**")
    for kk in ("SEM", "BSD", "EDS", "AFM", "interpretation", "conflicts", "missing"):
        if kk in it["narrative"]:
            st.markdown(f"- **{kk}** — {it['narrative'][kk]}")
    st.markdown("**E. Alternative actions**")
    alts = pd.DataFrame([{"action": a["action"], "instrument": a["instrument"], "targets": a["latent"],
                          "EIG (bits)": round(a["eig_bits"], 3), "d′": a.get("d_prime"), "est. time (s)": a.get("cost_s"),
                          "basis": a["basis"], "limitation": a["limitation"]} for a in r["alternatives"]])
    st.dataframe(alts, hide_index=True, width="stretch")
    st.markdown("**F. Decision explanation**")
    st.info(r["decision_explanation"])

    # G. export
    st.markdown("**G. Export**")
    e1, e2, e3 = st.columns(3)
    e1.download_button("Recommendations (JSON)", json.dumps(recs, indent=1, default=str), f"{m}_recommendations.json", "application/json")
    cols = ["rank", "feature_id", "field", "x_um", "y_um", "priority_score", "recommended_action", "instrument",
            "expected_information_gain_bits", "reason", "would_support_if", "would_contradict_if"]
    e2.download_button("Recommendations (CSV)", pd.DataFrame(recs)[cols].to_csv(index=False), f"{m}_recommendations.csv", "text/csv")
    rep = [f"# Measurement decision report — {S['display_name']}", "",
           "Recommendations for the operator; the software does not control the instrument. Priority is a ranking heuristic.", ""]
    for x in recs[:10]:
        rep += [f"## #{x['rank']} {x['feature_id']} ({x['feature_type']}) at ({x['x_um']:.2f}, {x['y_um']:.2f}) µm",
                f"- Action: **{x['recommended_action']}** — EIG {x['expected_information_gain_bits']:.2f} bits",
                f"- Why: {x['reason']}", f"- Support if: {x['would_support_if']}", f"- Contradict if: {x['would_contradict_if']}",
                f"- Decision: {x['decision_explanation']}", ""]
    e3.download_button("Decision report (Markdown)", "\n".join(rep), f"{m}_decision_report.md", "text/markdown")

    rv = jload(m, "retrospective_validation.json") or {}
    if rv:
        with st.expander("Retrospective validation (existing AFM data, hidden then revealed)"):
            for fn, d in rv.items():
                st.markdown(f"**{fn}** — {d['label']}")
                st.json({kk: v for kk, v in d.items() if kk not in ("rows", "label")}, expanded=True)
                rows = d.get("rows", [])
                if rows:
                    fr = go.Figure(go.Scatter(x=[x["predicted_eig_afm_bits"] for x in rows],
                                              y=[x["realized_entropy_reduction_T_bits"] for x in rows], mode="markers",
                                              marker=dict(color=SLOT[0], size=8, line=dict(color="white", width=1)),
                                              text=[x["feature_id"] for x in rows]))
                    fr.update_layout(height=320, xaxis_title="predicted EIG of AFM (bits)", yaxis_title="realised reduction (bits)",
                                     margin=dict(l=10, r=10, t=10, b=10))
                    st.plotly_chart(fr, width="stretch")
