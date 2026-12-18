"""Shared helpers for the GapSense AI dashboard."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "experiments", ROOT / "starter_kit"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from gapsense.data.catalog import load_catalog, load_image

ACCENT = "#38bdf8"
COLORS = {"random": "#94a3b8", "regular": "#a78bfa", "uncertainty": "#f59e0b",
          "uncertainty_structure": "#38bdf8", "temporal": "#34d399", "adaptive": "#f472b6", "structure": "#fb7185"}
METHOD_COLORS = {"nearest": "#64748b", "linear": "#94a3b8", "telea": "#a78bfa", "navier_stokes": "#c084fc",
                 "unet": "#f59e0b", "ensemble": "#38bdf8", "ensemble_nograd": "#fb7185", "temporal": "#34d399"}

CSS = """
<style>
.block-container {padding-top: 1.6rem; max-width: 1400px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.gs-badge {display:inline-block; padding:2px 10px; border-radius:999px; font-size:0.75rem;
  font-weight:600; letter-spacing:0.04em; text-transform:uppercase; margin-right:6px;}
.gs-eval {background:#7f1d1d; color:#fecaca; border:1px solid #ef4444;}
.gs-meas {background:#0c4a6e; color:#bae6fd; border:1px solid #0ea5e9;}
.gs-model {background:#14532d; color:#bbf7d0; border:1px solid #22c55e;}
.gs-synth {background:#713f12; color:#fde68a; border:1px solid #f59e0b;}
.gs-card {border:1px solid rgba(148,163,184,0.25); border-radius:10px; padding:0.8rem 1rem;
  background:rgba(15,23,42,0.55);}
.gs-kpi {font-size:1.6rem; font-weight:700; font-variant-numeric:tabular-nums;}
.gs-kpi-l {font-size:0.78rem; color:#94a3b8; text-transform:uppercase; letter-spacing:0.05em;}
</style>
"""


def page(title, subtitle=""):
    st.set_page_config(page_title=f"GapSense AI · {title}", page_icon="🔬", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown(f"## {title}")
    if subtitle:
        st.caption(subtitle)


def badge(text, kind="meas"):
    return f'<span class="gs-badge gs-{kind}">{text}</span>'


def kpi(col, label, value, help_=None):
    col.markdown(f'<div class="gs-card"><div class="gs-kpi-l">{label}</div><div class="gs-kpi">{value}</div></div>',
                 unsafe_allow_html=True)


@st.cache_data
def catalog():
    return load_catalog()


@st.cache_data
def image(file):
    cat = catalog()
    return load_image(cat[cat.file == file].iloc[0])


@st.cache_resource
def ensemble(d="outputs/models/sicm_ensemble", pattern="member_*.pt"):
    try:
        from gapsense.uncertainty.ensemble import Ensemble
    except ModuleNotFoundError as e:
        if e.name != "torch":
            raise
        st.error(f"PyTorch is not installed in the Python running this app (`{sys.executable}`). "
                 "Start the dashboard with the environment that has torch, e.g.\n\n"
                 "`E:\\gapsense\\venv\\Scripts\\python -m streamlit run app/Home.py`\n\n"
                 "or double-click `run_app.bat`.")
        st.stop()
    p = ROOT / d
    if not p.exists() or not list(p.glob(pattern)):
        return None
    return Ensemble.from_dir(p, pattern=pattern)


@st.cache_data
def csv(path):
    p = ROOT / path
    return pd.read_csv(p) if p.exists() else None


def heat(a, title="", cmap="Greys_r", zmin=None, zmax=None, height=330, mask_overlay=None, colorbar=True):
    a = np.asarray(a, float)
    if zmin is None:
        zmin, zmax = np.nanpercentile(a, [0.5, 99.5])
    fig = go.Figure(go.Heatmap(z=a, colorscale=cmap, zmin=zmin, zmax=zmax, showscale=colorbar,
                               colorbar=dict(thickness=10, len=0.85),
                               hovertemplate="x=%{x} y=%{y}<br>value=%{z:.4g}<extra></extra>"))
    if mask_overlay is not None:
        ov = np.where(mask_overlay, 1.0, np.nan)
        fig.add_trace(go.Heatmap(z=ov, colorscale=[[0, "rgba(239,68,68,0.45)"], [1, "rgba(239,68,68,0.45)"]],
                                 showscale=False, hoverinfo="skip"))
    fig.update_yaxes(autorange="reversed", scaleanchor="x", showticklabels=False, showgrid=False)
    fig.update_xaxes(showticklabels=False, showgrid=False)
    fig.update_layout(title=dict(text=title, font=dict(size=13)), height=height, margin=dict(l=4, r=4, t=34, b=4),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def style(fig, height=380):
    fig.update_layout(height=height, margin=dict(l=40, r=10, t=40, b=40), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.2),
                      font=dict(size=12))
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.15)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.15)")
    return fig


def no_model_warning():
    st.warning("No trained ensemble found in outputs/models/sicm_ensemble. Run "
               "`python experiments/train.py --config config/sicm.yaml --member k` for k = 0..4 first.")
