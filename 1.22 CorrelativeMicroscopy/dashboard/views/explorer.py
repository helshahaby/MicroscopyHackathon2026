import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from data import DIV, SEQ, arr, contour_lines, downsample, extent, jload, keys, select_material


def render():
    st.title("Dataset Explorer — multimodal viewer")
    m = select_material()
    if not m:
        return
    S = jload(m, "summary.json")
    field = st.sidebar.selectbox("Field", list(S["fields"]))
    layers = keys(m, f"{field}__layer__")
    prov = pd.DataFrame(S["fields"][field]["layers"])
    st.caption("All layers are resampled onto the field's reference grid using the estimated registrations. "
               "Registration status and σ for each layer are listed below — channels are never silently aligned.")
    default = [l for l in ("se", "bsd_composition", "afm_trace", "afm_topography", "eds_Cu_fraction_L", "eds_Nb",
                           "fire_stiffness") if l in layers][:4]
    chosen = st.multiselect("Channels (synchronised zoom: drag on any panel; up to 6)", layers, default=default or layers[:2],
                            max_selections=6)
    if not chosen:
        return
    ext = extent(m, field)
    cols = min(len(chosen), 3)
    rows = int(np.ceil(len(chosen) / cols))
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=chosen, shared_xaxes="all", shared_yaxes="all",
                        horizontal_spacing=0.04, vertical_spacing=0.08)
    for i, k in enumerate(chosen):
        a = downsample(arr(m, f"{field}__layer__{k}"), 300)   # display resolution only; analysis uses full data
        fin = np.isfinite(a)
        lo, hi = np.percentile(a[fin], [1, 99]) if fin.any() else (0, 1)
        cs = SEQ if k.startswith(("afm", "fire", "eds", "bsd_height")) else "gray"
        fig.add_trace(go.Heatmap(z=a, x=np.linspace(ext[0], ext[1], a.shape[1]), y=np.linspace(ext[2], ext[3], a.shape[0]),
                                 zmin=lo, zmax=hi, colorscale=cs, showscale=False,
                                 hovertemplate=f"{k}<br>x %{{x:.2f}} µm<br>y %{{y:.2f}} µm<br>%{{z:.4g}}<extra></extra>"),
                      row=i // cols + 1, col=i % cols + 1)
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(height=360 * rows, margin=dict(l=10, r=10, t=40, b=10))
    st.plotly_chart(fig, width="stretch")

    st.subheader("Overlay")
    c1, c2, c3 = st.columns(3)
    base = c1.selectbox("Base (grayscale)", layers, index=layers.index("se") if "se" in layers else 0)
    opts = [l for l in layers if l != base]
    pref = next((l for l in ("eds_Cu_fraction_L", "afm_trace", "afm_topography", "eds_Nb", "fire_stiffness", "bsd_composition")
                 if l in opts), opts[0])
    over = c2.selectbox("Overlay (contours)", opts, index=opts.index(pref))
    lev = c3.slider("Contour percentile (50 ≈ boundary between two phases)", 1, 99, 50)
    a = downsample(arr(m, f"{field}__layer__{base}"), 450)
    b = downsample(arr(m, f"{field}__layer__{over}"), 450)
    x = np.linspace(ext[0], ext[1], a.shape[1])
    y = np.linspace(ext[2], ext[3], a.shape[0])
    fa = np.isfinite(a)
    f2 = go.Figure(go.Heatmap(z=a, x=x, y=y, colorscale="gray", showscale=False,
                              zmin=np.percentile(a[fa], 1), zmax=np.percentile(a[fa], 99)))
    fb = np.isfinite(b)
    if fb.any():
        lv = float(np.percentile(b[fb], lev))
        cx, cy = contour_lines(b, lv, ext)
        f2.add_trace(go.Scatter(x=cx, y=cy, mode="lines", line=dict(color="#f47230", width=1.5), name=over,
                                  hoverinfo="skip"))
    f2.update_yaxes(autorange="reversed", scaleanchor="x")
    f2.update_layout(height=560, margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(f2, width="stretch")
    with st.expander("Layer provenance and registration status", expanded=False):
        st.dataframe(prov, width="stretch", hide_index=True)
    R = jload(m, "registration.json")
    with st.expander("Registration results (transformation parameters, quality, uncertainty)"):
        st.dataframe(pd.DataFrame([{"pair": k, "status": v["status"], "offset_um": v["world_offset_um"],
                                    "sigma_um": v.get("sigma_um"), "scale": v.get("scale"), "peak_NCC": v.get("peak_ncc"),
                                    "peak_z": v.get("peak_z"), "NMI stage": v.get("nmi_stage"),
                                    "NMI registered": v.get("nmi_registered"), "transform (ref→moving world)": v["transform_world"]}
                                   for k, v in R["results"].items()]), width="stretch", hide_index=True)
        for n in R.get("notes", []):
            st.write("•", n)
