import streamlit as st

from data import MATERIALS, available, fmt, jload


def render():
    st.title("MicroScope AI Copilot")
    st.markdown("**AI-guided correlative microscopy on real FusionScope SE · BSD · EDS · AFM data** — one analysis engine, "
                "three demonstrations:")
    c1, c2, c3 = st.columns(3)
    c1.markdown("#### 1 · BSD vs AFM\nMeasure the BSD detector geometry against AFM, predict surface slopes from four "
                "quadrants, and validate the estimate on held-out AFM data.")
    c2.markdown("#### 2 · Find a feature\nDetect features automatically and explain each one with measured SE, BSD, EDS and "
                "AFM evidence — and let you challenge the conclusion channel by channel.")
    c3.markdown("#### 3 · What to measure next\nRank uncertain or conflicting regions by expected information gain and "
                "recommend the next measurement, with alternatives.")
    av = available()
    if not av:
        st.error("No outputs found. Run `python run.py --all`.")
        return
    st.subheader("Analysis status")
    rows = []
    for m in MATERIALS:
        S = jload(m, "summary.json")
        if S is None:
            rows.append({"dataset": MATERIALS[m], "status": "not analysed"})
            continue
        reg = S["registration_status"]
        rows.append({"dataset": MATERIALS[m], "status": "analysed", "fields": ", ".join(S["fields"]),
                     "features": S["n_features_total"],
                     "registrations (reliable/uncertain/failed)": f"{sum(v == 'reliable' for v in reg.values())}/"
                                                                  f"{sum(v == 'uncertain' for v in reg.values())}/"
                                                                  f"{sum(v == 'failed' for v in reg.values())}",
                     "Demo 1 fields": ", ".join(S["demo1_fields"]) or "n/a (no BSD)",
                     "top recommendation": (S["top_recommendations"][0]["recommended_action"] + " @ " +
                                            S["top_recommendations"][0]["feature_id"]) if S["top_recommendations"] else "",
                     "runtime (s)": round(S["runtime_s"])})
    st.dataframe(rows, width="stretch", hide_index=True)
    m = st.selectbox("Material details", av, format_func=lambda x: MATERIALS[x])
    S = jload(m, "summary.json")
    k = st.columns(4)
    k[0].metric("Features", S["n_features_total"])
    k[1].metric("Fields", len(S["fields"]))
    k[2].metric("Ranked candidates", S["n_recommendations"])
    rv = S.get("retrospective_validation", {})
    if rv:
        f, v = next(iter(rv.items()))
        k[3].metric("Retrospective EIG↔realised (Spearman)", fmt(v.get("spearman_predicted_vs_realized"), 2),
                    help="Uses AFM already in the dataset — retrospective, not a new acquisition.")
    st.markdown("**Processing summary**")
    for fn, f in S["fields"].items():
        g = f["geometry"]
        st.markdown(f"- **{fn}** — {g['width_um']:.1f} × {g['height_um']:.1f} µm, pixel {g['pixel_x_um']:.4f} µm, "
                    f"{f['n_features']} features, {len(f['layers'])} registered layers")
    if S.get("warnings"):
        with st.expander("Data warnings found during loading"):
            for w in S["warnings"]:
                st.write("•", w)
