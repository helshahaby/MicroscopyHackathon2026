import numpy as np
import plotly.graph_objects as go
import streamlit as st

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # app/ (for common.py)
from common import badge, catalog, ensemble, heat, image, kpi, no_model_warning, page, style
from gapsense.evaluation.metrics import evaluate_case
from gapsense.masking.masks import PATTERNS, make_mask
from gapsense.models.baselines import BASELINES

page("Reconstruction Studio", "Deep-ensemble reconstruction with calibrated per-pixel uncertainty vs classical "
     "baselines. Measured pixels are always returned unchanged.")
cat = catalog()
files = list(cat[cat.split == "test"].file) + list(cat[cat.split != "test"].file)
default = st.session_state.get("selected_file", files[0])
c1, c2, c3, c4 = st.columns([3, 2, 1, 1])
file = c1.selectbox("Image (test split listed first)", files, index=files.index(default) if default in files else 0)
pattern = c2.selectbox("Pattern", PATTERNS, index=PATTERNS.index(st.session_state.get("mask_pattern", "random_lines")))
frac = c3.select_slider("Missing", [0.1, 0.2, 0.4, 0.6, 0.8], value=st.session_state.get("mask_frac", 0.6)
                        if st.session_state.get("mask_frac", 0.6) in [0.1, 0.2, 0.4, 0.6, 0.8] else 0.6)
seed = c4.number_input("Seed", 0, 10**6, st.session_state.get("mask_seed", 0))
row = cat[cat.file == file].iloc[0]
if row.split != "test":
    st.warning(f"This image belongs to the **{row.split}** split (seen during training/model selection). "
               "Use test images to judge generalisation.")

gt = image(file)
mask = make_mask(gt.shape, pattern, frac, seed=int(seed))
observed = np.where(mask, 0.0, gt)                    # what the instrument recorded
ens = ensemble()
if ens is None:
    no_model_warning()
    st.stop()


@st.cache_data(show_spinner="Running ensemble…")
def run(file, pattern, frac, seed):
    o = ens.predict(observed, mask)
    return {k: v for k, v in o.items()}


o = run(file, pattern, frac, int(seed))
base_name = st.radio("Classical baseline", ["laplace", "linear", "navier_stokes", "nearest", "telea"], horizontal=True)
base = BASELINES[base_name](observed, mask)
m_ens = evaluate_case(gt, o["mean"], mask, o["std"])
m_base = evaluate_case(gt, base, mask)

k = st.columns(5)
kpi(k[0], "PSNR missing px (ensemble)", f"{m_ens['PSNR']:.2f} dB")
kpi(k[1], f"PSNR ({base_name})", f"{m_base['PSNR']:.2f} dB")
kpi(k[2], "SSIM missing px", f"{m_ens['SSIM']:.3f}")
kpi(k[3], "coverage of 90 % interval", f"{m_ens['coverage_90']:.2f}")
kpi(k[4], "uncertainty ↔ error r", f"{m_ens['uncertainty_vs_error_Pearson']:.2f}")

lo, hi = np.percentile(gt, [0.5, 99.5])
r1 = st.columns(3)
r1[0].markdown(badge("evaluation only", "eval"), unsafe_allow_html=True)
r1[0].plotly_chart(heat(gt, "ground truth", zmin=lo, zmax=hi), use_container_width=True)
r1[1].markdown(badge("measured data", "meas"), unsafe_allow_html=True)
r1[1].plotly_chart(heat(np.where(mask, np.nan, gt), f"observation ({100*mask.mean():.0f} % missing)", zmin=lo, zmax=hi),
                   use_container_width=True)
r1[2].markdown(badge("model output", "model"), unsafe_allow_html=True)
r1[2].plotly_chart(heat(o["mean"], "ensemble mean", zmin=lo, zmax=hi), use_container_width=True)

r2 = st.columns(3)
err = np.abs(o["mean"] - gt)
emax = np.percentile(err[mask], 99) if mask.any() else 1
r2[0].markdown(badge("evaluation only", "eval"), unsafe_allow_html=True)
r2[0].plotly_chart(heat(err, "|error| (ensemble)", cmap="Inferno", zmin=0, zmax=emax), use_container_width=True)
r2[1].markdown(badge("model output", "model"), unsafe_allow_html=True)
r2[1].plotly_chart(heat(o["std"], "predictive std (calibrated)", cmap="Inferno", zmin=0, zmax=emax / 1.645 * 1.0),
                   use_container_width=True)
r2[2].markdown(badge("model output", "model"), unsafe_allow_html=True)
r2[2].plotly_chart(heat(base, f"{base_name} baseline", zmin=lo, zmax=hi), use_container_width=True)

st.markdown("#### Pixel inspection: 90 % prediction interval along a line")
missing_rows = np.where(mask.any(1))[0]
y = st.slider("Row", 0, gt.shape[0] - 1, int(missing_rows[len(missing_rows) // 2]) if len(missing_rows) else 0)
x = np.arange(gt.shape[1])
fig = go.Figure()
fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[o["mean"][y] + 1.645 * o["std"][y], (o["mean"][y] - 1.645 * o["std"][y])[::-1]],
                         fill="toself", fillcolor="rgba(56,189,248,0.25)", line=dict(width=0), name="90 % interval"))
fig.add_trace(go.Scatter(x=x, y=o["mean"][y], line=dict(color="#38bdf8", width=2), name="ensemble mean"))
fig.add_trace(go.Scatter(x=x, y=base[y], line=dict(color="#94a3b8", width=1, dash="dot"), name=base_name))
fig.add_trace(go.Scatter(x=x, y=gt[y], line=dict(color="#ef4444", width=1), name="ground truth (eval only)"))
for mm in o["member_means"]:
    fig.add_trace(go.Scatter(x=x, y=mm[y], line=dict(color="rgba(245,158,11,0.35)", width=1), showlegend=False,
                             hoverinfo="skip"))
fig.update_layout(xaxis_title="x (px)", yaxis_title="height (stored units)")
st.plotly_chart(style(fig, 360), use_container_width=True)
st.caption(f"Orange lines: individual ensemble members ({len(o['member_means'])}). Row {y} is "
           f"{'missing' if mask[y].all() else 'partially measured' if mask[y].any() else 'measured'}.")

with st.expander("All metrics (official starter-kit evaluate.compute_metrics, missing pixels)"):
    import pandas as pd
    st.dataframe(pd.DataFrame({"ensemble": m_ens, base_name: m_base}).T, use_container_width=True)
