import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data import MATERIALS, OUT, SLOT


def render():
    st.title("Cross-Material Analysis")
    p = OUT / "cross_material" / "cross_material_evaluation.json"
    if not p.exists():
        st.warning("Run `python run.py --report` to build the cross-material evaluation.")
        return
    X = json.load(open(p, encoding="utf-8"))
    st.caption(X["note"])
    df = pd.DataFrame(X["table"])
    st.dataframe(df, hide_index=True, width="stretch")
    ok = df[df.get("n_features").notna()] if "n_features" in df else df
    if len(ok):
        c1, c2 = st.columns(2)
        f1 = go.Figure(go.Bar(x=[MATERIALS.get(m, m) for m in ok["material"]], y=ok["n_features"], marker_color=SLOT[0],
                              text=ok["n_features"], textposition="outside"))
        f1.update_layout(height=320, title="Detected features", margin=dict(l=10, r=10, t=40, b=10))
        c1.plotly_chart(f1, width="stretch")
        f2 = go.Figure(go.Bar(x=[MATERIALS.get(m, m) for m in ok["material"]], y=ok["median_equivalent_diameter_um"],
                              marker_color=SLOT[0], text=[f"{v:.2f}" for v in ok["median_equivalent_diameter_um"]], textposition="outside"))
        f2.update_layout(height=320, title="Median feature equivalent diameter (µm)", margin=dict(l=10, r=10, t=40, b=10))
        c2.plotly_chart(f2, width="stretch")
    st.subheader("Demo 1 across materials (BSD vs AFM)")
    rows = [{"material": m, "field": f, **{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in d.items()}}
            for m, det in X["detail"].items() for f, d in det.get("demo1", {}).items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch") if rows else st.write("n/a")
    st.subheader("What generalises — and what is material-specific")
    st.dataframe(pd.DataFrame(X["generalisation"]), hide_index=True, width="stretch")
    st.subheader("Material-specific limitations")
    for m, L in X["material_limitations"].items():
        st.markdown(f"**{MATERIALS.get(m, m)}**")
        for x in L:
            st.markdown(f"- {x}")
    st.subheader("Registration quality per material")
    for m, det in X["detail"].items():
        st.markdown(f"**{MATERIALS.get(m, m)}**")
        st.dataframe(pd.DataFrame([{"pair": k, **v} for k, v in det["registration"].items()]), hide_index=True, width="stretch")
