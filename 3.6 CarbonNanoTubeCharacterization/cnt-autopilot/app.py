"""CNT AUTOPILOT - Autonomous Carbon Nanotube Characterization (Streamlit dashboard).

streamlit run app.py

Everything shown is computed: frames come from the official tem_sim simulator (live, or the shared cache of real
frames), measurements from the CNT Vision engine, decisions from the agent. Ground truth appears ONLY in the
"Scientific Results" offline-evaluation panel, behind an explicit toggle, and never feeds the agent.
"""
from __future__ import annotations

import io
import json
import os
import pickle
import time
import zipfile
from pathlib import Path

os.environ.setdefault("TEM_GPU", "0")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from cnt_autopilot.active_learning.agent import Agent
from cnt_autopilot.active_learning.policies import POLICIES
from cnt_autopilot.bayesian.prior import Q, DiameterPosterior, load_library
from cnt_autopilot.config import DEFAULT as CONFIG_PATH, agent_config
from cnt_autopilot.data.samples import list_samples
from cnt_autopilot.reporting.populations import find_populations
from cnt_autopilot.reporting.figures import LABELS, POLICY_COLORS, SERIES, SURFACE, TEXT, TEXT2, annotate, plotly_layout
from cnt_autopilot.simulator.controller import Imaging
from cnt_autopilot.simulator.session import LiveMicroscope, ReplayMicroscope
from cnt_autopilot.vision.measure import measure_frame

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="CNT Autopilot", page_icon=None, layout="wide")

st.markdown(f"""
<style>
:root {{ --accent: #338ced; }}
.stApp {{ background: {SURFACE}; color: {TEXT}; }}
section[data-testid="stSidebar"] {{ background: #141414; border-right: 1px solid #2e2e2e; }}
.brand {{ font-family: 'Segoe UI', system-ui, sans-serif; letter-spacing: .32em; font-weight: 700; font-size: 1.55rem; color: {TEXT}; margin: 0; }}
.sub {{ color: {TEXT2}; letter-spacing: .08em; margin-top: .1rem; font-size: .95rem; }}
.card {{ background: #202020; border: 1px solid #2e2e2e; border-radius: 10px; padding: .7rem .9rem; }}
.card .k {{ color: {TEXT2}; font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; }}
.card .v {{ color: {TEXT}; font-size: 1.35rem; font-weight: 600; font-variant-numeric: tabular-nums; }}
.card .u {{ color: {TEXT2}; font-size: .8rem; }}
.reason {{ background: #1d2633; border-left: 3px solid var(--accent); padding: .6rem .8rem; border-radius: 6px; color: {TEXT}; }}
.pill {{ display:inline-block; padding:.08rem .5rem; border-radius: 99px; border:1px solid #3a3a3a; color:{TEXT2}; font-size:.75rem; margin-right:.3rem; }}
</style>""", unsafe_allow_html=True)


def card(col, k, v, u=""):
    col.markdown(f'<div class="card"><div class="k">{k}</div><div class="v">{v}</div><div class="u">{u}</div></div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def samples(split: str):
    return {s.sid: s for s in list_samples(split)}


@st.cache_resource(show_spinner=False)
def library():
    return load_library(ROOT / "models" / "prior_library.json")


def lib_for(split, sid):
    return [t for t in library() if not (split == "train" and t.name == sid)]


def vision_for(split, sid):
    if split == "train":
        with open(ROOT / "models" / "chunk_model_cv.pkl", "rb") as fh:
            return pickle.load(fh)[sid]
    return "default"


def zoomable_frame(rgb, dx_nm_native, n_native, height=720, key=""):
    """Annotated frame as an interactive Plotly image: scroll / box-drag to zoom, drag to pan, double-click to reset.
    Axes are in nm (the annotated image may be upscaled for crisp overlays)."""
    import base64
    import cv2

    ok, png = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    px_nm = dx_nm_native * n_native / rgb.shape[1]
    fig = go.Figure(go.Image(source="data:image/png;base64," + base64.b64encode(png.tobytes()).decode(), x0=px_nm / 2, dx=px_nm, y0=px_nm / 2, dy=px_nm,
                             hovertemplate="x %{x:.1f} nm, y %{y:.1f} nm<extra></extra>"))
    fig.update_layout(height=height, margin=dict(l=40, r=10, t=10, b=40), dragmode="zoom", paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
                      font=dict(color=TEXT2), uirevision=key)
    fig.update_xaxes(title="x (nm)", showgrid=False, zeroline=False, constrain="domain")
    fig.update_yaxes(title="y (nm)", showgrid=False, zeroline=False, scaleanchor="x", autorange="reversed")
    st.plotly_chart(fig, use_container_width=True, key=f"frame_{key}",
                    config={"scrollZoom": True, "displaylogo": False, "toImageButtonOptions": {"format": "png", "filename": f"frame_{key}"}})


def population_panel(est, measured, prior_q=None, truth_q=None, key=""):
    """Estimated diameter distribution as a density, with the measured histogram and each distinct population
    (peak) marked and labelled. Returns the populations table."""
    grid, dens, pops = find_populations(est)
    fig = go.Figure()
    if len(measured):
        fig.add_trace(go.Histogram(x=measured, histnorm="probability density", nbinsx=min(40, max(8, len(measured) // 2)), name=f"measured tubes (n={len(measured)})",
                                   marker=dict(color=SERIES[0], line=dict(color=SURFACE, width=1)), opacity=0.45))
    for qv, nm, colr, dash in ((prior_q, "reactor prior", POLICY_COLORS["reactor_only"], "dot"), (truth_q, "truth (offline)", TEXT, "dash")):
        if qv is not None:
            g2, d2, _ = find_populations(qv)
            fig.add_trace(go.Scatter(x=g2, y=d2, name=nm, line=dict(color=colr, width=1.5, dash=dash)))
    fig.add_trace(go.Scatter(x=grid, y=dens, name="estimated distribution", line=dict(color=POLICY_COLORS["autopilot"], width=3)))
    ymax = float(dens.max()) if len(dens) else 1.0
    for i, p in enumerate(pops):
        fig.add_vrect(x0=p["lo_nm"], x1=p["hi_nm"], fillcolor=SERIES[i % len(SERIES)], opacity=0.07, line_width=0)
        fig.add_vline(x=p["peak_nm"], line=dict(color=SERIES[i % len(SERIES)], width=2, dash="dash"))
        fig.add_annotation(x=p["peak_nm"], y=ymax * (1.08 - 0.12 * (i % 2)), text=f"<b>P{i + 1}</b> {p['median_nm']:.1f} nm · {p['mass'] * 100:.0f}%",
                           showarrow=False, font=dict(color=TEXT, size=13), bgcolor="rgba(20,20,20,0.75)")
    title = f"Estimated diameter distribution: {len(pops)} population{'s' if len(pops) != 1 else ''} detected"
    fig = plotly_layout(fig, title, 400, "outer diameter (nm)", "probability density (1/nm)").update_layout(hovermode="closest", barmode="overlay")
    fig.update_yaxes(range=[0, ymax * 1.2])
    st.plotly_chart(fig, use_container_width=True, key=f"pop_{key}")
    P = pd.DataFrame([{"population": f"P{i + 1}", "median d (nm)": p["median_nm"], "peak d (nm)": p["peak_nm"],
                       "range (nm)": f"{p['lo_nm']:.1f} – {p['hi_nm']:.1f}", "share of tubes": f"{p['mass'] * 100:.0f}%"} for i, p in enumerate(pops)])
    return P.round(2)


# ------------------------------------------------------------------------------------------------ header + sidebar
st.markdown('<p class="brand">CNT AUTOPILOT</p><p class="sub">Autonomous Carbon Nanotube Characterization &middot; tem_sim digital twin</p>',
            unsafe_allow_html=True)

with st.sidebar:
    st.header("A · Experiment setup")
    split = st.selectbox("Dataset", ["eval", "train"], help="eval: 25 held-out syntheses; train: 33 (agent uses leave-one-out prior + held-out vision fold)")
    S = samples(split)
    sid = st.selectbox("Sample", list(S), index=0)
    sample = S[sid]
    cfg0 = agent_config()
    policy_name = st.selectbox("Strategy", ["autopilot", "fixed", "greedy", "random", "reactor_only"], format_func=lambda p: LABELS[p])
    seed = st.number_input("Policy seed", 0, 99, 0)
    budget = st.slider("Instrument-time budget (s)", 10, 300, int(cfg0.stop.budget_s), 5)
    adaptive = st.toggle("Adaptive stopping", value=policy_name == "autopilot", disabled=policy_name != "autopilot")
    mode = st.radio("Microscope", ["Replay (cached real frames)", "Live (simulator clock)"],
                    help="Replay serves real frames from the shared cache and acquires any missing frame live; Live drives the simulator in real time.")
    c1, c2 = st.columns(2)
    init = c1.button("Initialize", type="primary", use_container_width=True)
    reset = c2.button("Reset", use_container_width=True)
    st.caption(f"Config: `{CONFIG_PATH.relative_to(ROOT)}`")

if reset:
    for k in ("agent", "scope", "sel_frame"):
        st.session_state.pop(k, None)

if init:
    cfg = agent_config(budget_s=float(budget), adaptive=bool(adaptive))
    if mode.startswith("Live"):
        from cnt_autopilot.simulator.controller import TEMController

        scope = LiveMicroscope(TEMController(sample, seed=0))
        cache = None
    else:
        scope = ReplayMicroscope(sample, seed=0)
        cache = scope.cache
    agent = Agent(sample.reactor, lib_for(split, sid), scope, cfg, measure_cache=cache, vision_model=vision_for(split, sid))
    agent.keep_frames = True
    agent.record_trace = True
    pol = POLICIES[policy_name](seed=int(seed)) if policy_name in ("random", "autopilot") else POLICIES[policy_name]()
    agent.start(pol)
    st.session_state.update(agent=agent, scope=scope, run_meta={"split": split, "sid": sid, "policy": policy_name, "seed": int(seed),
                                                                "budget_s": budget, "adaptive": adaptive, "mode": mode})

agent: Agent | None = st.session_state.get("agent")

# ------------------------------------------------------------------------------------------------ reactor strip
r = sample.reactor
cols = st.columns(6)
card(cols[0], "Sample", f"{split}/{sid}")
card(cols[1], "Catalyst", f"{r.catalyst_nm:g}", "nm")
card(cols[2], "Temperature", f"{r.temperature_C:g}", "°C")
card(cols[3], "Feed", f"{r.feed:g}")
card(cols[4], "Growth time", f"{r.time_min:g}", "min")
if agent:
    card(cols[5], "Instrument time", f"{agent.scope.t:.1f}", f"s of {agent.cfg.stop.budget_s:.0f} s")
else:
    card(cols[5], "Agent", "idle", "press Initialize")

tabs = st.tabs(["Live microscope", "CNT vision", "Autonomous agent", "Scientific results", "Benchmark", "Export"])

# ------------------------------------------------------------------------------------------------ B. live microscope
with tabs[0]:
    if not agent:
        st.info("Initialize a session in the sidebar (A). The reactor-informed prior is shown below.")
        p = DiameterPosterior(r, lib_for(split, sid), cfg0.prior)
        lo, hi = p.quantile_band(0.1, 0.9)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=np.r_[Q, Q[::-1]], y=np.r_[hi, lo[::-1]], fill="toself", fillcolor="rgba(152,135,239,0.18)", line=dict(width=0),
                                 name="80% credible band", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=Q, y=p.parametric_quantiles(), line=dict(color=POLICY_COLORS["reactor_only"], width=2), name="prior (posterior median)"))
        st.plotly_chart(plotly_layout(fig, "Reactor-informed prior: diameter quantile function", 380, "quantile", "outer diameter (nm)"), use_container_width=True)
        st.write("Most similar training syntheses:", ", ".join(f"{n} (w={w:.2f})" for n, _, w in p.top_templates(5)))
    else:
        b1, b2, b3, b5, b4 = st.columns([1, 1, 1, 1.2, 3])
        n_steps = b3.number_input("steps", 1, 200, 10, label_visibility="collapsed")
        do1 = b1.button("Step", use_container_width=True, disabled=agent.done)
        doN = b2.button(f"Run {n_steps}", use_container_width=True, disabled=agent.done)
        doAll = b5.button("Run to stop", use_container_width=True, type="primary", disabled=agent.done,
                          help="Run until the agent's own stopping rule (or the budget) ends the session")
        nxt = agent.next_action() if not agent.done else None
        if nxt is not None and nxt.kind != "stop":
            b4.markdown(f'<div class="reason"><b>Next action:</b> {nxt.kind} at ({nxt.x * 1e6:.2f}, {nxt.y * 1e6:.2f}) µm'
                        f'{" · " + nxt.imaging.name if nxt.imaging else ""}<br><span style="color:{TEXT2}">{nxt.reason}</span></div>', unsafe_allow_html=True)
        elif agent.done:
            b4.success(f"Stopped: {agent.stop_reason}")
        img_slot, info_slot = st.columns([3, 2])
        prog = st.empty()
        if do1 or doN or doAll:
            k = 1 if do1 else int(n_steps) if doN else agent.cfg.stop.max_frames
            for i in range(k):
                prog.progress((i + 1) / k, text=f"acquiring {i + 1}/{k} ...")
                if agent.step() is None or agent.done:
                    break
            prog.empty()
            nxt = agent.next_action() if not agent.done else None
            st.rerun()
        if agent.frames:
            obs, meas, act = agent.frames[-1]
            img_slot.image(annotate(obs.image, meas, obs.dx), caption=f"Last frame: {act.kind} · {obs.imaging} · {obs.dx * 1e9:.2f} nm/px · "
                           f"{len(meas)} tubes measured", use_container_width=True)
            with info_slot:
                c = obs.controls
                st.markdown("**Microscope settings (frame)**")
                st.dataframe(pd.DataFrame({"control": ["mag", "obj.focus", "c2 (intensity)", "exposure", "ht"],
                                           "value": [f"{c['mag']:.0f} x", f"{c['obj.focus'] * 1e9:.0f} nm", f"{c['c2']:.2f}", f"{c['exposure']:.2f} s",
                                                     f"{c['ht'] / 1e3:.0f} kV"]}), hide_index=True, use_container_width=True)
                st.markdown(f"**Stage** x = {obs.stage[0] * 1e6:.3f} µm, y = {obs.stage[1] * 1e6:.3f} µm  \n"
                            f"**Dose rate** {obs.dose_rate * 1e-20:.1f} e/Å²/s · max accumulated {agent.scope.max_dose:.0f} e/Å²")
                ev = agent.scope.events
                tm = sum(e.t1 - e.t0 for e in ev if e.kind == "move")
                ta = sum(e.t1 - e.t0 for e in ev if e.kind == "acquire")
                st.markdown(f"**Time** acquiring {ta:.1f} s · stage travel {tm:.1f} s · frames {len(agent.decisions)}")
                # stage map of visited positions
                D = pd.DataFrame(agent.decisions_table())
                fig = go.Figure()
                for kind, colr in (("survey", SERIES[0]), ("zoom", SERIES[1])):
                    sub = D[D.kind == kind]
                    fig.add_trace(go.Scatter(x=sub.x_um, y=sub.y_um, mode="markers", marker=dict(size=8, color=colr, line=dict(width=1, color=SURFACE)),
                                             name=kind, text=sub.reason, hovertemplate="%{x:.2f}, %{y:.2f} µm<br>%{text}<extra></extra>"))
                fig.update_yaxes(scaleanchor="x", autorange="reversed")
                st.plotly_chart(plotly_layout(fig, "Stage positions visited", 320, "x (µm)", "y (µm)").update_layout(hovermode="closest"),
                                use_container_width=True)
        st.markdown("**Measurement history**")
        if agent.decisions:
            st.dataframe(pd.DataFrame(agent.decisions_table())[["step", "t", "kind", "imaging", "x_um", "y_um", "new_tubes", "n_tubes", "u_total", "q50"]]
                         .round(3), hide_index=True, use_container_width=True, height=220)

    with st.expander("Manual acquisition (operator controls, live simulator)"):
        m1, m2, m3, m4, m5 = st.columns(5)
        mag = m1.number_input("mag (x)", 1000, 500000, 100000, 5000)
        foc = m2.number_input("obj.focus (nm)", -20000, 2000, -300, 50)
        exp_ = m3.number_input("exposure (s)", 0.05, 10.0, 1.0, 0.05)
        sx = m4.number_input("stage x (µm)", -500.0, 500.0, 0.0, 0.5)
        sy = m5.number_input("stage y (µm)", -500.0, 500.0, 0.0, 0.5)
        if st.button("Acquire one frame"):
            from cnt_autopilot.simulator.controller import TEMController

            if "manual_ctl" not in st.session_state or st.session_state.get("manual_sid") != (split, sid):
                st.session_state.manual_ctl = TEMController(sample, seed=0)
                st.session_state.manual_sid = (split, sid)
            ctl = st.session_state.manual_ctl
            with st.spinner("moving stage and exposing ..."):
                ctl.move_to(sx * 1e-6, sy * 1e-6)
                o = ctl.acquire(Imaging("manual", float(mag), foc * 1e-9, float(exp_)))
                ms = measure_frame(o.image, o.dx)
            st.image(annotate(o.image, ms, o.dx), caption=f"{o.dx * 1e9:.3f} nm/px · instrument clock {ctl.t:.1f} s · {len(ms)} tubes", use_container_width=True)

# ------------------------------------------------------------------------------------------------ C. vision
with tabs[1]:
    if not agent or not agent.frames:
        st.info("Run a few acquisitions first.")
    else:
        zoom_ids = [i for i, (_, _, a) in enumerate(agent.frames) if a.kind == "zoom"]
        show = st.radio("Frames", ["Zoomed-in frames", "All frames"], horizontal=True, index=0 if zoom_ids else 1,
                        help="Zoom frames (100-200 kx) carry the precise diameters; survey frames (10 kx) find candidates")
        ids = zoom_ids if show.startswith("Zoom") and zoom_ids else list(range(len(agent.frames)))
        if show.startswith("Zoom") and not zoom_ids:
            st.caption("No zoom frame yet: showing survey frames.")
        j = st.select_slider("Frame", options=list(range(len(ids))), value=len(ids) - 1,
                             format_func=lambda j: f"{j + 1}/{len(ids)} (step {ids[j] + 1})") if len(ids) > 1 else 0
        idx = ids[j]
        obs, meas, act = agent.frames[idx]
        st.markdown(f'<span class="pill">{act.kind}</span><span class="pill">{obs.imaging}</span>'
                    f'<span class="pill">{obs.controls["mag"]:.0f} x</span><span class="pill">{obs.dx * 1e9:.3f} nm/px</span>'
                    f'<span class="pill">{len(meas)} tubes measured</span>', unsafe_allow_html=True)
        lc, rc = st.columns([3, 2])
        with lc:
            labels = st.checkbox("Show tube labels", value=True, help="Hide the text labels to inspect the tube walls when zoomed in")
            zoomable_frame(annotate(obs.image, meas, obs.dx, show_labels=labels), obs.dx * 1e9, obs.image.shape[1], key=f"vision_{idx}")
            st.caption("Scroll or drag a box to zoom, drag to pan (pan tool in the toolbar), double-click to reset. "
                       "Lines: tube axis and outer boundaries (axis ± d/2); colour = confidence (blue ≥ 0.6, yellow 0.3–0.6, red < 0.3); "
                       "every tube is also labelled with its diameter.")
        if meas:
            T = pd.DataFrame([{"#": i, "outer d (nm)": t.d_nm, "± sd (nm)": t.sd_nm, "raw fit (nm)": t.d_raw_nm, "inner (nm)": t.inner_nm,
                               "visible length (nm)": t.length_nm, "confidence": t.confidence, "SNR": t.snr, "flags": ", ".join(t.flags) or "—",
                               "chunks": len(t.chunks)} for i, t in enumerate(meas)]).round(3)
            rc.dataframe(T, hide_index=True, use_container_width=True)
            k = rc.selectbox("Cross-section of tube", list(range(len(meas))))
            from cnt_autopilot.diameter.profile_model import model_curve
            from cnt_autopilot.vision.common import align_profiles, normalize, sample_profiles

            ch = max(meas[k].chunks, key=lambda c: c.length_nm)
            rel = normalize(obs.image.astype(float), max(30.0 / (obs.dx * 1e9), 32.0))
            r0 = ch.fit.r_o
            du = float(np.clip(r0 / 10, 0.5, 2.0))
            u, _, prof = sample_profiles(rel, ch.seg, max(4.0 * ch.seg.scale_px, 3.0 / (obs.dx * 1e9)) + 2.0 / (obs.dx * 1e9), 1.0, du, 1.0)
            prof = prof[np.isfinite(prof).all(1)]
            mean, _ = align_profiles(u, prof, max(1.0, 0.25 * r0))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=u * obs.dx * 1e9, y=mean, name="aligned mean profile", line=dict(color=TEXT2, width=2)))
            fig.add_trace(go.Scatter(x=u * obs.dx * 1e9, y=model_curve(u, ch.fit), name="projected-annulus fit", line=dict(color=SERIES[0], width=2)))
            rc.plotly_chart(plotly_layout(fig, f"Tube #{k}: profile across the axis ({len(prof)} profiles averaged)", 300, "offset (nm)", "relative intensity"),
                            use_container_width=True)

# ------------------------------------------------------------------------------------------------ D. agent
with tabs[2]:
    if not agent:
        st.info("Initialize a session.")
    else:
        est = agent.estimate()
        lo, hi = agent.post.quantile_band(0.1, 0.9)
        c = st.columns(5)
        d_, sd_, w_ = agent.pop.arrays()
        card(c[0], "Unique tubes (evidence)", f"{len(d_)}", f"{len(agent.pop.tubes)} detected incl. candidates")
        card(c[1], "Effective sample size", f"{agent.pop.n_eff():.1f}")
        card(c[2], "Expected W1 error", f"{agent.u_total():.3f}", "nm (posterior, no truth)")
        card(c[3], "Median diameter", f"{np.interp(0.5, Q, est):.2f}", f"nm (10–90%: {np.interp(.1, Q, est):.2f}–{np.interp(.9, Q, est):.2f}) · "
             f"{len(find_populations(est)[2])} population(s)")
        card(c[4], "Status", "stopped" if agent.done else "running", agent.stop_reason[:60] if agent.done else "")
        l, rr = st.columns(2)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=np.r_[Q, Q[::-1]], y=np.r_[hi, lo[::-1]], fill="toself", fillcolor="rgba(51,140,237,0.16)", line=dict(width=0),
                                 name="posterior 80% band", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=Q, y=DiameterPosterior(r, lib_for(split, sid), agent.cfg.prior).parametric_quantiles(), name="reactor prior",
                                 line=dict(color=POLICY_COLORS["reactor_only"], width=2, dash="dot")))
        fig.add_trace(go.Scatter(x=Q, y=est, name="current estimate", line=dict(color=POLICY_COLORS["autopilot"], width=2)))
        l.plotly_chart(plotly_layout(fig, "Estimated diameter distribution (quantile function)", 380, "quantile", "outer diameter (nm)"), use_container_width=True)
        with rr:
            pop_tab = population_panel(est, d_, key="agent")
        if len(pop_tab):
            st.markdown("**Distinct diameter populations (peaks of the estimate)**")
            st.dataframe(pop_tab, hide_index=True, use_container_width=True)
        nxt = agent.next_action() if not agent.done else None
        if nxt is not None and nxt.kind != "stop":
            st.markdown(f'<div class="reason"><b>Recommended next action:</b> {nxt.kind} · {nxt.imaging.name if nxt.imaging else ""} at '
                        f'({nxt.x * 1e6:.2f}, {nxt.y * 1e6:.2f}) µm<br>{nxt.reason}</div>', unsafe_allow_html=True)
        s = agent.cfg.stop
        st.markdown("**Stopping criteria**")
        rate = getattr(agent._policy, "last_best_rate", None)
        crit = pd.DataFrame([
            {"criterion": "time budget", "threshold": f"{s.budget_s:.0f} s", "current": f"{agent.scope.t:.1f} s", "met": agent.scope.t >= s.budget_s},
            {"criterion": "expected W1 error (adaptive)", "threshold": f"≤ {s.u_target} nm & stable", "current": f"{agent.u_total():.3f} nm", "met": agent.u_total() <= s.u_target},
            {"criterion": "value of next acquisition (adaptive)", "threshold": f"< {s.min_value_rate:g} nm/s × {s.patience}",
             "current": "—" if rate is None else f"{rate:.2e} nm/s", "met": bool(rate is not None and rate < s.min_value_rate)},
            {"criterion": "dose per µm² cell", "threshold": f"{s.max_dose_e_per_A2:g} e/Å²", "current": f"{agent.scope.max_dose:.0f} e/Å²", "met": agent.scope.max_dose >= s.max_dose_e_per_A2},
            {"criterion": "minimum tubes before adaptive stop", "threshold": f"{s.min_tubes}", "current": f"{len(d_)}", "met": len(d_) >= s.min_tubes}])
        st.dataframe(crit, hide_index=True, use_container_width=True)
        st.caption(f"Adaptive stopping is {'ON' if s.adaptive else 'OFF (runs to budget)'}. Most probable training templates: "
                   + ", ".join(f"{n} (shift {e:+.2f}, w={w:.2f})" for n, e, w in agent.post.top_templates(4)))
        st.markdown("**Decision history (why each measurement was taken)**")
        if agent.decisions:
            st.dataframe(pd.DataFrame(agent.decisions_table())[["step", "t", "kind", "imaging", "value", "cost_s", "new_tubes", "u_total", "reason"]]
                         .round(4), hide_index=True, use_container_width=True, height=300)

# ------------------------------------------------------------------------------------------------ E. results
with tabs[3]:
    if not agent or not agent.decisions:
        st.info("Run the agent first.")
    else:
        D = pd.DataFrame(agent.decisions_table())
        reveal = st.toggle("Offline evaluation: compare with ground truth (never used by the agent)", value=False)
        tq_show = None
        if reveal:
            from cnt_autopilot.evaluation.truth import truth_quantiles

            tq_show = truth_quantiles(split)[sid]
        pop_tab = population_panel(agent.estimate(), agent.pop.arrays()[0], DiameterPosterior(r, lib_for(split, sid), agent.cfg.prior).parametric_quantiles(),
                                   tq_show, key="results")
        if len(pop_tab):
            st.dataframe(pop_tab, hide_index=True, use_container_width=True)
        fig = go.Figure()
        for col, name, colr in (("q10", "10th percentile", SERIES[2]), ("q50", "median", SERIES[0]), ("q90", "90th percentile", SERIES[1])):
            fig.add_trace(go.Scatter(x=D.t, y=D[col], name=name, line=dict(color=colr, width=2), mode="lines+markers", marker=dict(size=5)))
        st.plotly_chart(plotly_layout(fig, "Distribution evolution during acquisition", 340, "instrument time (s)", "outer diameter (nm)"), use_container_width=True)
        fig = go.Figure(go.Scatter(x=D.t, y=D.u_total, line=dict(color=SERIES[0], width=2), name="expected W1 error"))
        st.plotly_chart(plotly_layout(fig, "Agent's own uncertainty (no ground truth)", 260, "instrument time (s)", "expected W1 (nm)"), use_container_width=True)
        tq_df = pd.DataFrame({"quantile": [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]})
        est = agent.estimate()
        lo, hi = agent.post.quantile_band(0.1, 0.9)
        tq_df["estimate (nm)"] = np.interp(tq_df["quantile"], Q, est)
        tq_df["posterior 10% (nm)"] = np.interp(tq_df["quantile"], Q, lo)
        tq_df["posterior 90% (nm)"] = np.interp(tq_df["quantile"], Q, hi)
        st.markdown("**Estimated quantiles**")
        st.dataframe(tq_df.round(3), hide_index=True)
        st.divider()
        if reveal and split in ("train", "eval"):
            from cnt_autopilot.evaluation.benchmark import estimate_from
            from cnt_autopilot.evaluation.truth import truth_quantiles

            tq = truth_quantiles(split)[sid]
            prior_q = DiameterPosterior(r, lib_for(split, sid), agent.cfg.prior).parametric_quantiles()
            curve = [float(np.abs(estimate_from(t["pq"].astype(float), t.get("de", t["d"]), t.get("we", t["w"]), agent.cfg.prior.alpha) - tq).mean()) for t in agent.trace]
            c = st.columns(3)
            card(c[0], "Official W1 now", f"{np.abs(est - tq).mean():.3f}", "nm")
            card(c[1], "Reactor-only W1", f"{np.abs(prior_q - tq).mean():.3f}", "nm")
            card(c[2], "Tubes measured", f"{len(agent.pop.arrays()[0])}")
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=Q, y=tq, name="truth", line=dict(color=TEXT, width=1.5, dash="dash")))
            fig.add_trace(go.Scatter(x=Q, y=prior_q, name="reactor prior", line=dict(color=POLICY_COLORS["reactor_only"], width=2)))
            fig.add_trace(go.Scatter(x=Q, y=est, name="estimate", line=dict(color=POLICY_COLORS["autopilot"], width=2)))
            st.plotly_chart(plotly_layout(fig, "Estimate vs truth (offline)", 340, "quantile", "outer diameter (nm)"), use_container_width=True)
            if curve:
                fig = go.Figure(go.Scatter(x=[t["t"] for t in agent.trace], y=curve, line=dict(color=SERIES[0], width=2), name="W1"))
                st.plotly_chart(plotly_layout(fig, "Official W1 vs instrument time (this session)", 280, "instrument time (s)", "W1 (nm)"), use_container_width=True)

# ------------------------------------------------------------------------------------------------ F. benchmark
with tabs[4]:
    bdir = ROOT / "outputs" / "report"
    tab_file = bdir / "summary_eval.csv"
    if not tab_file.exists():
        st.info("No benchmark report yet: run `python experiments/benchmark.py` then `python experiments/make_report.py`.")
    else:
        bsplit = st.radio("Split", [p.stem.split("_")[1] for p in sorted(bdir.glob("summary_*.csv"))], horizontal=True)
        summ = pd.read_csv(bdir / f"summary_{bsplit}.csv", index_col=0)
        rmd = bdir / f"REPORT_{bsplit}.md"
        if rmd.exists():
            lines = rmd.read_text(encoding="utf-8").splitlines()
            st.markdown(f"##### {lines[0].lstrip('# ')}")
            st.caption(next((l for l in lines[1:6] if l.startswith("Samples")), ""))
        off = bdir / f"official_score_{bsplit}.txt"
        if off.exists() and (bdir / f"per_sample_{bsplit}.csv").exists():
            per_s = dict(l.split() for l in off.read_text().strip().splitlines()[:-1])
            ran = [s_ for s_ in pd.read_csv(bdir / f"per_sample_{bsplit}.csv").sid if s_ in per_s]
            st.success(f"Verified with the official score.py: mean W1 = {np.mean([float(per_s[s_]) for s_ in ran]):.3f} nm over the {len(ran)} "
                       f"evaluated samples (autopilot, adaptive stop; ground truth used only for scoring).")
        st.markdown("**Strategy comparison (per-sample means; seeds averaged within sample)**")
        sv = summ.rename(index=lambda p: LABELS.get(p, p))
        st.dataframe(sv.round(3), use_container_width=True)
        hj = bdir / f"headline_{bsplit}.json"
        if hj.exists():
            H = json.loads(hj.read_text())
            c = st.columns(4)
            for col, (k, lab, unit) in zip(c, [("autopilot_stop_w1", "Autopilot W1 (adaptive)", "nm"), ("fixed_w1", "Fixed raster W1", "nm"),
                                                ("time_saving_vs_fixed", "Time to match fixed", "median fraction of fixed's time"),
                                                ("autopilot_stop_t", "Autopilot mean time", "s")]):
                v = H.get(k)
                card(col, lab, "—" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v), unit)
        curves = bdir / f"curves_{bsplit}.json"
        if curves.exists():
            C = json.loads(curves.read_text())
            for key, xt in (("t", "instrument time (s)"), ("n", "acquisitions")):
                fig = go.Figure()
                for pol in ["autopilot", "fixed", "greedy", "random"]:
                    if pol in C[key]:
                        m, se = np.array(C[key][pol]["mean"]), np.array(C[key][pol]["se"])
                        g = np.array(C[key]["grid"])
                        fig.add_trace(go.Scatter(x=np.r_[g, g[::-1]], y=np.r_[m + se, (m - se)[::-1]], fill="toself", line=dict(width=0),
                                                 fillcolor=POLICY_COLORS[pol], opacity=0.15, showlegend=False, hoverinfo="skip"))
                        fig.add_trace(go.Scatter(x=g, y=m, name=LABELS[pol], line=dict(color=POLICY_COLORS[pol], width=2)))
                st.plotly_chart(plotly_layout(fig, f"Accuracy vs {xt}", 360, xt, "mean official W1 (nm)"), use_container_width=True)
        pt = bdir / f"paired_tests_{bsplit}.csv"
        if pt.exists():
            T = pd.read_csv(pt)
            T.insert(0, "comparison", T.a + " vs " + T.b)
            st.markdown("**Paired per-sample comparison** (wins = lower W1 on the same sample; negative mean difference favours the first)")
            st.dataframe(T.drop(columns=["a", "b"]).round(4), hide_index=True, use_container_width=True)
            st.caption("With 6–7 samples per split these tests are descriptive; none of the differences is statistically significant on the held-out split.")
        png = bdir / f"per_sample_{bsplit}.png"
        if png.exists():
            st.image(str(png), caption="Per-sample W1 by strategy", use_container_width=True)
        ps = bdir / f"per_sample_{bsplit}.csv"
        if ps.exists():
            P = pd.read_csv(ps)
            st.markdown("**Per-sample results**")
            st.dataframe(P.round(3), hide_index=True, use_container_width=True)
            st.download_button("Download per-sample CSV", P.to_csv(index=False), f"per_sample_{bsplit}.csv", "text/csv")
        md = bdir / "REPORT.md"
        if md.exists():
            st.download_button("Download benchmark report (Markdown)", md.read_text(encoding="utf-8"), "REPORT.md", "text/markdown")

# ------------------------------------------------------------------------------------------------ G. export
with tabs[5]:
    st.markdown("**This session**")
    if agent and agent.decisions:
        meta = st.session_state.get("run_meta", {})
        pred = agent.predictions()
        buf = io.BytesIO()
        np.savez(buf, **{sid: pred})
        st.download_button("predictions.npz (this sample, official format)", buf.getvalue(), f"predictions_{split}_{sid}.npz")
        rows = [{"uid": t.uid, "d_nm": t.d_nm, "sd_nm": t.sd_nm, "confidence": t.confidence, "evidence": t.evidence, "ipw": t.ipw,
                 "imaging": t.imaging, "first_imaging": t.first_imaging, "n_obs": t.n_obs, "flags": "|".join(t.flags),
                 "x_a_um": t.a[0] * 1e6, "y_a_um": t.a[1] * 1e6, "x_b_um": t.b[0] * 1e6, "y_b_um": t.b[1] * 1e6} for t in agent.pop.tubes]
        st.download_button("measurements.csv", pd.DataFrame(rows).to_csv(index=False), f"measurements_{split}_{sid}.csv", "text/csv")
        log = {"meta": meta, "reactor": r.as_dict(), "summary": agent.summary(), "decisions": agent.decisions_table(),
               "config": CONFIG_PATH.read_text() if CONFIG_PATH.exists() else None}
        st.download_button("experiment_log.json", json.dumps(log, indent=1, default=float), f"log_{split}_{sid}.json", "application/json")
        from cnt_autopilot.reporting.figures import distribution_png

        tmp = ROOT / "outputs" / f"_session_{split}_{sid}.png"
        distribution_png(agent.estimate(), Q, agent.pop.arrays()[0], tmp, prior_q=DiameterPosterior(r, lib_for(split, sid), agent.cfg.prior).parametric_quantiles(),
                         title=f"{split}/{sid} estimate")
        st.download_button("distribution.png", tmp.read_bytes(), f"distribution_{split}_{sid}.png", "image/png")
    else:
        st.caption("Run a session to export its predictions, measurements and log.")
    st.markdown("**Benchmark artefacts**")
    sub = ROOT / "outputs" / "submission"
    if sub.exists():
        for f in sorted(sub.glob("*.npz")):
            st.download_button(f"{f.name} (official format, all samples of the split)", f.read_bytes(), f.name)
    rep = ROOT / "outputs" / "report"
    if rep.exists():
        zb = io.BytesIO()
        with zipfile.ZipFile(zb, "w") as z:
            for f in rep.glob("*"):
                z.write(f, f.name)
            if CONFIG_PATH.exists():
                z.write(CONFIG_PATH, "autopilot.toml")
        st.download_button("Report bundle (plots, tables, config) .zip", zb.getvalue(), "cnt_autopilot_report.zip")
    if CONFIG_PATH.exists():
        st.download_button("Reproducibility configuration (autopilot.toml)", CONFIG_PATH.read_text(), "autopilot.toml")
