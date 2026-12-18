import numpy as np
import plotly.express as px
import streamlit as st

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # app/ (for common.py)
from common import badge, catalog, heat, image, page, style

page("Dataset Explorer", "Zenodo record 24306933 - SICM images (LBNI, IBI, EPFL). Splits are by sequence/session.")
cat = catalog()

c1, c2, c3 = st.columns([1, 1, 2])
split = c1.selectbox("Split", ["all", "train", "val", "test"])
sub = cat if split == "all" else cat[cat.split == split]
seq = c2.selectbox("Sequence / session", ["all"] + sorted(sub.sequence.unique()))
sub = sub if seq == "all" else sub[sub.sequence == seq]
c3.dataframe(cat.groupby(["split", "sequence"]).agg(frames=("file", "size"), size=("stored_shape", "first"),
                                                     dtype=("dtype", "first"), temporal=("temporal", "first")),
             height=180, use_container_width=True)

idx = st.slider("Image", 0, len(sub) - 1, 0) if len(sub) > 1 else 0
r = sub.iloc[idx]
st.session_state["selected_file"] = r.file
a = image(r.file)
left, right = st.columns([3, 2])
left.plotly_chart(heat(a, f"{r.file}", height=430), use_container_width=True)
with right:
    st.markdown(badge("measured data", "meas") + badge(r.split, "model"), unsafe_allow_html=True)
    st.json({"file": r.file, "modality": r.modality, "sequence": r.sequence, "frame": int(r.frame),
             "stored shape": r.stored_shape, "dtype": r["dtype"], "value range": [r.vmin, r.vmax],
             "time stamp": str(r.timestamp) if str(r.timestamp) != "NaT" else None,
             "time-lapse": bool(r.temporal), "split": r.split})
    fig = px.histogram(x=a.ravel(), nbins=120, log_y=True, labels={"x": "stored value"})
    fig.update_traces(marker_color="#38bdf8")
    st.plotly_chart(style(fig, 230), use_container_width=True)
st.caption("Selected image is passed to the other pages. Values are shown on the stored (original) scale.")

if r.temporal and seq != "all":
    st.markdown("#### Frame-to-frame change (live cells move between frames)")
    prev = sub[(sub.sequence == r.sequence) & (sub.frame == r.frame - 1)]
    if len(prev):
        d = a - image(prev.iloc[0].file)
        lim = np.percentile(np.abs(d), 99.5)
        st.plotly_chart(heat(d, "frame t − frame t−1", cmap="RdBu", zmin=-lim, zmax=lim), use_container_width=True)
