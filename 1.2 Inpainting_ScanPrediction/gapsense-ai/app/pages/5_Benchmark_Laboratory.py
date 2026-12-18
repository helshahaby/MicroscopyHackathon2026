import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # app/ (for common.py)
from common import METHOD_COLORS, ROOT, badge, csv, page, style

page("Benchmark Laboratory", "All methods on identical test images and masks (deterministic seeds). Official "
     "starter-kit metrics on missing pixels, original intensity scale.")
df = csv("outputs/benchmark/all_cases.csv")
if df is None:
    st.warning("Run experiments/benchmark.py and experiments/merge_results.py first.")
    st.stop()
methods = list(df.method.unique())
sel = st.multiselect("Methods", methods, default=methods)
d = df[df.method.isin(sel)]
metric = st.radio("Metric", ["PSNR", "SSIM", "Pearson", "MSE", "gradient_Pearson", "spectrum_error",
                             "distribution_distance"], horizontal=True)

c1, c2 = st.columns(2)
g = d.groupby(["method", "fraction"])[metric].mean().reset_index()
fig = px.line(g, x="fraction", y=metric, color="method", markers=True, color_discrete_map=METHOD_COLORS)
fig.update_layout(title=f"{metric} vs missing fraction (mean over test cases)", xaxis_title="missing fraction")
c1.plotly_chart(style(fig), use_container_width=True)
g = d.groupby(["method", "pattern"])[metric].mean().reset_index()
fig = px.bar(g, x="pattern", y=metric, color="method", barmode="group", color_discrete_map=METHOD_COLORS)
fig.update_layout(title=f"{metric} by masking pattern")
c2.plotly_chart(style(fig), use_container_width=True)

c1, c2 = st.columns(2)
g = d.groupby(["method", "sequence"])[metric].mean().reset_index()
fig = px.bar(g, x="sequence", y=metric, color="method", barmode="group", color_discrete_map=METHOD_COLORS)
fig.update_layout(title=f"{metric} by unseen test sequence (generalisation)")
c1.plotly_chart(style(fig), use_container_width=True)
rel = csv("outputs/calibration/reliability_test.csv")
if rel is not None:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(color="#64748b", dash="dash"), name="ideal"))
    for m, gg in rel.groupby("method"):
        fig.add_trace(go.Scatter(x=gg.nominal, y=gg.empirical, mode="lines+markers", name=m,
                                 line=dict(color=METHOD_COLORS.get(m.split(" ")[0], None))))
    fig.update_layout(title="Reliability diagram: central Gaussian intervals (test)", xaxis_title="nominal coverage",
                      yaxis_title="empirical coverage")
    c2.plotly_chart(style(fig), use_container_width=True)

st.markdown("#### Summary table")
cols = [c for c in ["PSNR", "SSIM", "Pearson", "MSE", "gradient_Pearson", "spectrum_error", "distribution_distance",
                    "coverage_90", "cov_50", "miscalibration", "uncertainty_vs_error_Pearson", "grad_mag_ratio"]
        if c in d]
st.dataframe(d.groupby("method")[cols].mean().sort_values("PSNR", ascending=False).style.format("{:.4g}"),
             use_container_width=True)
piv = d[d.fraction == 0.6].pivot_table(index="pattern", columns="method", values="PSNR")
st.markdown("PSNR at 60 % missing, by pattern (dB)")
st.dataframe(piv.style.format("{:.2f}").background_gradient(axis=1, cmap="Blues"), use_container_width=True)

ab = csv("outputs/ablation/ablation_summary.csv")
if ab is not None:
    st.markdown("#### Ablations")
    st.dataframe(ab, use_container_width=True)
stem = csv("outputs/stem/stem_synthetic_cases.csv")
if stem is not None:
    st.markdown("#### STEM lattice preservation " + badge("synthetic", "synth"), unsafe_allow_html=True)
    st.dataframe(stem.groupby("method")[["PSNR", "SSIM", "spectrum_error", "lattice_spacing_err_pct",
                                          "lattice_angle_err_deg", "bragg_intensity_ratio"]].mean().round(4),
                 use_container_width=True)

st.download_button("Download all benchmark cases (CSV)", df.to_csv(index=False).encode(), "gapsense_benchmark.csv",
                   "text/csv")
