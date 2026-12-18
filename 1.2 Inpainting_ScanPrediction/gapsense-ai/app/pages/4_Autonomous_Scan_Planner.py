import numpy as np
import plotly.graph_objects as go
import streamlit as st

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # app/ (for common.py)
from common import COLORS, badge, catalog, csv, ensemble, heat, image, no_model_warning, page, style
from gapsense.acquisition.planner import PlannerInput, ScanSimulator, initial_rows, line_priority, run_loop
from gapsense.evaluation.metrics import official_metrics

page("Autonomous Scan Planner", "Closed loop: partial scan → reconstruct → uncertainty → choose lines → measure → "
     "reconstruct. Planners see measured data and model outputs only; the simulator alone holds ground truth.")
ens = ensemble()
if ens is None:
    no_model_warning()
    st.stop()
cat = catalog()
files = list(cat[cat.split == "test"].file)
default = st.session_state.get("selected_file")
c = st.columns([3, 1, 1, 1])
file = c[0].selectbox("Test image", files, index=files.index(default) if default in files else 0)
init_frac = c[1].select_slider("Initial scan", [0.2, 0.3, 0.4, 0.5], value=0.4)
budget = c[2].select_slider("Extra budget", [0.1, 0.2, 0.3], value=0.2)
rounds = c[3].select_slider("Rounds", [1, 2, 4, 8], value=4)
gt = image(file)
H = gt.shape[0]
init = initial_rows(H, init_frac, "regular")
nb = int(round(budget * H))


def recon(measured, mask):
    o = ens.predict(measured, mask)
    return o["mean"], o["std"]


@st.cache_data(show_spinner="Simulating acquisition for all strategies…")
def simulate(file, init_frac, budget, rounds):
    out = {}
    for s in ["random", "regular", "uncertainty", "uncertainty_structure"]:
        res = run_loop(ScanSimulator(gt), recon, s, init, nb, rounds=rounds, rng=np.random.default_rng(0))
        out[s] = [dict(lines=h["lines"], rows=h.get("rows_added", []), recon=h["recon"], std=h["std"], mask=h["mask"],
                       psnr=official_metrics(gt, h["recon"], None)["PSNR"]) for h in res.history]
    return out


sim = simulate(file, init_frac, budget, rounds)
strategy = st.radio("Inspect strategy", list(sim), index=3, horizontal=True)
hist = sim[strategy]
k = st.slider("Round", 0, len(hist) - 1, 0)
h = hist[k]

left, right = st.columns([3, 2])
with left:
    st.markdown(badge("model output", "model") + badge("measured data", "meas"), unsafe_allow_html=True)
    mean_obs = np.isnan(np.where(h["mask"], np.nan, 0.0))
    fig = heat(h["std"], f"predictive std, round {k} ({h['lines']} / {H} lines measured)", cmap="Inferno", height=420)
    for r in h["rows"]:
        fig.add_hline(y=r, line=dict(color="#38bdf8", width=1.5))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Blue lines: lines the planner chose to measure next.")
with right:
    inp = PlannerInput(np.where(h["mask"], np.nan, gt), frozenset(np.where(~h["mask"].all(1))[0].tolist()),
                       h["recon"], h["std"])
    comps = line_priority(inp, 1, 0.5, 2.0, 0)
    fig = go.Figure()
    y = np.arange(H)
    for name, col in (("variance", "#f59e0b"), ("structure", "#a78bfa")):
        fig.add_trace(go.Scatter(x=comps[name], y=y, name=name, line=dict(color=col, width=1)))
    p = comps["priority"] / max(comps["priority"].max(), 1e-12)
    fig.add_trace(go.Scatter(x=p, y=y, name="priority", line=dict(color="#38bdf8", width=2.5)))
    for r in h["rows"]:
        fig.add_hline(y=r, line=dict(color="rgba(56,189,248,0.35)", width=1))
    fig.update_yaxes(autorange="reversed", title="line (row)")
    fig.update_xaxes(title="normalised score")
    st.plotly_chart(style(fig, 420), use_container_width=True)
    if h["rows"]:
        top = h["rows"][:5]
        st.markdown("**Why these lines?** " + "; ".join(
            f"row {r}: variance {comps['variance'][r]:.2f}, structure {comps['structure'][r]:.2f}" for r in top)
            + ". Priority = variance × (1 + 2·structure) + 0.5·max-std, spread to neighbours (expected error "
              "reduction), greedy with neighbour suppression.")

st.markdown("#### Strategy comparison on this image (equal budget)")
fig = go.Figure()
for s, hh in sim.items():
    fig.add_trace(go.Scatter(x=[x["lines"] / H for x in hh], y=[x["psnr"] for x in hh], mode="lines+markers",
                             name=s, line=dict(color=COLORS[s], width=3 if s == strategy else 1.5)))
fig.update_layout(xaxis_title="fraction of lines measured", yaxis_title="whole-image PSNR (dB, eval only)")
st.plotly_chart(style(fig, 360), use_container_width=True)

A = csv("outputs/acquisition/acquisition_A.csv")
if A is not None:
    st.markdown("#### Test-set results (experiments/acquisition.py, part A)")
    fin = A.groupby(["file", "budget", "strategy"]).tail(1)
    t = fin.groupby(["budget", "strategy"])[["full_PSNR", "initmiss_PSNR", "full_SSIM"]].mean().unstack(1).round(3)
    st.dataframe(t, use_container_width=True)
B = csv("outputs/acquisition/acquisition_B.csv")
if B is not None:
    st.markdown("#### Next-frame line skipping on the unseen time-lapse (part B)")
    fig = go.Figure()
    for (s, m), g in B[B.budget == B.budget.min()].groupby(["strategy", "model"]):
        fig.add_trace(go.Scatter(x=g.frame, y=g.full_PSNR, name=f"{s} / {m}", mode="lines",
                                 line=dict(color=COLORS.get(s, "#ccc"), dash="dot" if m == "temporal_model" else None)))
    fig.update_layout(xaxis_title="frame", yaxis_title="whole-image PSNR (dB)",
                      title=f"budget {B.budget.min():.0%} of lines per frame, lines chosen before acquisition")
    st.plotly_chart(style(fig, 360), use_container_width=True)
