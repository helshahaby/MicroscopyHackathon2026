"""Cascade Hunters - interactive scientific dashboard.

    streamlit run app.py

Reads the artefacts written by the scripts (outputs/, submissions/) and runs live inference with the calibration-aware
matcher. Measured, simulated and predicted data are labelled as such everywhere.
"""
import io, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from cascade_ai.data import setup_data, theory_table, theory_names, load_theory, labels_array  # noqa: E402

setup_data()
import cascade_hunters as ch  # noqa: E402

st.set_page_config(page_title="Cascade Hunters", layout="wide")
OUT = ROOT / "outputs"
# palette: categorical slots in fixed order; single-hue sequential ramps per data kind (official style of the kit)
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
SEQ = dict(theory=[[0, "#f7fafd"], [0.33, "#d5e4f5"], [0.66, "#008ce3"], [1, "#00204d"]],
           pseudo=[[0, "#fdf9f6"], [0.33, "#f6cfc4"], [0.66, "#db4f3d"], [1, "#7a1c12"]],
           exp=[[0, "#fafaf8"], [0.33, "#d9d9d4"], [0.66, "#6e6e6a"], [1, "#0a0a0a"]])
DIV = [[0, "#257de0"], [0.5, "#e8e8e8"], [1, "#ec4647"]]


def jload(p, default=None):
    p = OUT / p
    return json.loads(p.read_text()) if p.exists() else default


def heat(E, y, M, kind="pseudo", title="", ylab="gate (V)", zmax=None, diverging=False):
    z = np.asarray(M).T
    zmax = zmax or float(np.nanpercentile(np.abs(z) if diverging else z, 99.5))
    fig = go.Figure(go.Heatmap(x=E, y=y, z=z, colorscale=DIV if diverging else SEQ[kind],
                               zmin=-zmax if diverging else 0, zmax=zmax,
                               hovertemplate="E=%{x:.1f} meV<br>" + ylab + "=%{y:.2f}<br>value=%{z:.3f}<extra></extra>"))
    fig.update_layout(title=title, xaxis_title="energy / bias (meV)", yaxis_title=ylab, height=430,
                      margin=dict(l=50, r=10, t=40, b=40))
    return fig


@st.cache_resource(show_spinner="Building the candidate bank (86 cascades x 6 resolutions)...")
def matcher():
    from cascade_ai.matcher import Matcher
    return Matcher()


@st.cache_data
def tau():
    s = jload("ensemble_summary.json", {})
    return s.get("tau", 370.0)


def infer(didv, gate):
    from cascade_ai.posterior import softmax, decide
    out = matcher().fit(didv, gate)
    post = softmax(tau() * (out["scores"] - out["scores"].max()))[None, :]
    return out, post[0], decide(post)[0]


page = st.sidebar.radio("Page", ["Overview", "Spectrum Explorer", "Parameter Inference", "Model Evaluation",
                                 "Real Experiment Analysis", "Reproducibility"])
st.sidebar.caption("Data: omniscale-ai/cascade-hunters (theory: IPT grid, CC BY 4.0; experiments: see dataset READMEs).")

# --------------------------------------------------------------------------------------------------------- Overview
if page == "Overview":
    st.title("Cascade Hunters: reading magic-angle graphene with calibration-aware inference")
    st.markdown("""
Each pseudo-experiment is one of **86 IPT theory cascades** (θ, ε, w0/w1) passed through a model of an STM measurement
(broadening, noise, **gate and bias miscalibration**, tip gating). The baseline correlates the map with undistorted theory
on the *nominal* gate calibration, and fails when the calibration is off.

**Our method** fits, for every candidate cascade, the instrument itself (gate map including its non-linearity, bias offset,
tip-induced gating, energy resolution) and scores the best-fitting rendering: a profile likelihood over nuisance parameters.
The 86 scores become a calibrated posterior; the reported point maximises the posterior probability of a *near hit*.
""")
    summ = jload("ensemble_summary.json", {})
    sets = summ.get("sets", {})
    c = st.columns(4)
    c[0].metric("Theory cascades", "86")
    c[1].metric("Test pseudo-experiments", "240")
    if "dev" in sets:
        c[2].metric("Dev score (official scorer)", f"{sets['dev']['score']['overall']:.3f}", f"{sets['dev']['score']['overall'] - 0.833:+.3f} vs baseline 0.833")
    if "holdout" in sets:
        c[3].metric("Synthetic holdout (n=300)", f"{sets['holdout']['score']['overall']:.3f}", f"{sets['holdout']['score']['overall'] - 0.840:+.3f} vs baseline 0.840")
    tab = pd.DataFrame(theory_table())[["name", "theta", "eps", "w0w1", "n_points", "nu_max"]]
    st.subheader("The theory grid")
    st.dataframe(tab.pivot_table(index=["w0w1", "theta"], columns="eps", values="n_points", aggfunc="first"), width="stretch")
    st.caption("Cells: number of converged filling points (nu >= 0) of each IPT cascade; empty = not on the grid.")

# ------------------------------------------------------------------------------------------------ Spectrum Explorer
elif page == "Spectrum Explorer":
    st.title("Spectrum Explorer")
    src = st.radio("Source", ["theory (IPT)", "pseudo-experiment (dev)", "pseudo-experiment (test)", "real experiment"], horizontal=True)
    emax = st.slider("energy window |E| (meV)", 20, 120, 60)
    from cascade_ai.preprocess import prep
    from cascade_ai.features import physics_features, canonical_map, energies, per_nu, NU_CANON
    if src == "theory (IPT)":
        name = st.selectbox("cascade", theory_names(), index=theory_names().index("th1.06_xi10_eps6"))
        c = load_theory(name)
        comp = st.radio("component", ["A_f", "A_c", "A_f + 0.15 A_c"], horizontal=True)
        A = dict(A_f=c.Af, A_c=c.Ac).get(comp, c.Af + 0.15 * c.Ac)
        s = np.abs(c.w) <= emax
        st.plotly_chart(heat(c.w[s], c.nu, A[:, s].T, "theory", f"simulated: {name}", "filling nu"), width="stretch")
        from cascade_ai.qmc import cascade_metrics
        m, r = cascade_metrics(c.nu, c.w, c.Af, tol=4.0, side=(0, 1, 2, 3))
        st.write("Cascade metrics (pinned-window width / pin onset / reset, per integer interval, nu >= 0):")
        st.dataframe(pd.DataFrame([m]).round(3), width="stretch")
    elif src.startswith("pseudo"):
        split = "dev" if "dev" in src else "test"
        pid = st.selectbox("id", ch.pseudo_ids(split))
        pe = ch.load_pseudo(pid, split)
        sel = np.abs(pe["bias"]) <= emax
        col = st.columns(2)
        col[0].plotly_chart(heat(pe["bias"][sel], pe["gate"], pe["didv"][sel], "pseudo", f"raw dI/dV (nS), {pid} [{pe['meta']['level']}]"), width="stretch")
        X = prep(pe["didv"], pe["bias"])
        E60 = pe["bias"][np.abs(pe["bias"]) <= 60]
        col[1].plotly_chart(heat(E60, pe["gate"], X, "pseudo", "preprocessed (column-normalised, smoothed)"), width="stretch")
        C = canonical_map(pe["didv"], pe["gate"])
        d = per_nu(C, energies())
        fig = go.Figure()
        for k, cc in zip(("ridge", "upper", "lower"), (C1, C2, C3)):
            fig.add_trace(go.Scatter(x=d[k], y=NU_CANON, mode="markers", name=k, marker=dict(size=8, color=cc)))
        fig.update_layout(title="detected cascade features (edge-calibrated nu)", xaxis_title="E (meV)", yaxis_title="nu", height=420)
        st.plotly_chart(fig, width="stretch")
        if split == "dev":
            a = ch.dev_answers()[pid]
            st.info(f"Answer (dev only): {a['cascade']}  - profile {a['profile']}")
    else:
        exps = ch.list_experiments()
        ds = st.selectbox("dataset", [k for k in exps if k in ("wong2020", "oh2021", "choi2021natphys", "zhang2026", "xiao2026")])
        panel = st.selectbox("panel", [p for p in exps[ds] if not p.startswith("mu_") and "dmu" not in p and "fig2c" not in p and "fig3" not in p or ds == "wong2020"])
        e = ch.load_experiment(ds, panel)
        if "didv" in e and e["didv"].ndim == 2:
            g = e.get("gate", e.get("gate_index"))
            sel = np.abs(e["bias"]) <= emax
            st.plotly_chart(heat(e["bias"][sel], g, e["didv"][sel], "exp", f"measured: {ds}/{panel}"), width="stretch")
            st.caption(e["panel_meta"].get("description", ""))
        else:
            st.write("This panel is not a dI/dV map.")

# ---------------------------------------------------------------------------------------------- Parameter Inference
elif page == "Parameter Inference":
    st.title("Parameter Inference")
    st.markdown("Select a pseudo-experiment or upload a `.npz` with `bias` (mV, Wong 2020 low-res grid: 188 points -75..74.6), "
                "`gate` (V) and `didv` (n_bias, n_gate).")
    mode = st.radio("input", ["dev", "test", "upload"], horizontal=True)
    didv = gate = None; truth = None
    if mode == "upload":
        f = st.file_uploader("npz", type="npz")
        if f is not None:
            r = np.load(io.BytesIO(f.read()))
            didv, gate = r["didv"].astype(float), r["gate"].astype(float)
    else:
        pid = st.selectbox("id", ch.pseudo_ids(mode))
        pe = ch.load_pseudo(pid, mode)
        didv, gate = pe["didv"], pe["gate"]
        if mode == "dev":
            truth = ch.dev_answers()[pid]
    if didv is not None and st.button("Run inference", type="primary"):
        with st.spinner("profiling 86 candidates over gate map, bias offset, tip gating and resolution..."):
            out, post, dec = infer(didv, gate)
        c = st.columns(4)
        c[0].metric("theta (deg)", f"{dec['theta']:.3f}", f"± {dec['theta_sigma']:.3f} (1σ)", delta_color="off")
        c[1].metric("epsilon", f"{dec['eps']:.2f}", f"± {dec['eps_sigma']:.2f} (1σ)", delta_color="off")
        c[2].metric("w0/w1", f"{dec['w0w1']:.2f}", f"± {dec['w0w1_sigma']:.2f} (1σ)", delta_color="off")
        c[3].metric("P(near hit)", f"{dec['p_near']:.3f}")
        if truth:
            st.success(f"dev answer: theta={truth['theta']}, eps={truth['eps']}, w0/w1={truth['w0w1']} ({truth['profile']}, {truth['level']})")
        names = theory_names(); order = np.argsort(-out["scores"])[:5]
        rows = []
        for k in order:
            n = out["nuisance"][k]
            rows.append(dict(cascade=names[k], corr=round(out["scores"][k], 4), posterior=round(float(post[k]), 4),
                             **{kk: round(v, 3) for kk, v in n.items() if kk != "stage"}))
        st.subheader("Top-5 candidate simulations and their fitted instrument")
        st.dataframe(pd.DataFrame(rows), width="stretch")
        st.caption("V_cnp, dV_per_nu, c_nl: fitted gate map; dE0, gamma_tip: bias offset and tip gating; scale: resolution (x nominal).")
        # data vs best template
        from cascade_ai.preprocess import prep, WONG_BIAS
        from cascade_ai.matcher import nearest_index, SHIFTS, SHIFT_STEP, SHIFT_MAX, _inv
        k = order[0]; n = out["nuisance"][k]; cd = matcher().bank.cands[k]
        X = prep(didv, WONG_BIAS)
        nu = _inv(gate, n["V_cnp"], n["dV_per_nu"], n["c_nl"])
        idx = nearest_index(cd["nu"], nu)
        s_i = list(matcher().bank.scales).index(n["scale"])
        P = matcher().bank.templates(dict(cd, L=cd["L"][s_i:s_i + 1]), SHIFTS)[0]
        kk = np.clip(np.round((n["dE0"] + n["gamma_tip"] * nu + SHIFT_MAX) / SHIFT_STEP).astype(int), 0, len(SHIFTS) - 1)
        M = np.stack([P[a, b] for a, b in zip(kk, idx)], 1)
        E = WONG_BIAS[np.abs(WONG_BIAS) <= 60]
        cols = st.columns(3)
        zmax = float(np.percentile(X, 99.5))
        cols[0].plotly_chart(heat(E, nu, X, "pseudo", "data (fitted nu axis)", "nu", zmax), width="stretch")
        cols[1].plotly_chart(heat(E, nu, M, "theory", f"best rendering: {names[k]}", "nu", zmax), width="stretch")
        cols[2].plotly_chart(heat(E, nu, X - M, title="residual", ylab="nu", zmax=zmax / 2, diverging=True), width="stretch")
        st.subheader("Which features drive the decision")
        st.markdown("Per filling column, the correlation gain of the best model over the runner-up: where the two candidates "
                    "disagree is what decides (typically the reset positions and branch energies).")
        k2 = order[1]; n2 = out["nuisance"][k2]; cd2 = matcher().bank.cands[k2]
        nu2 = _inv(gate, n2["V_cnp"], n2["dV_per_nu"], n2["c_nl"]); idx2 = nearest_index(cd2["nu"], nu2)
        s2 = list(matcher().bank.scales).index(n2["scale"])
        P2 = matcher().bank.templates(dict(cd2, L=cd2["L"][s2:s2 + 1]), SHIFTS)[0]
        kk2 = np.clip(np.round((n2["dE0"] + n2["gamma_tip"] * nu2 + SHIFT_MAX) / SHIFT_STEP).astype(int), 0, len(SHIFTS) - 1)
        M2 = np.stack([P2[a, b] for a, b in zip(kk2, idx2)], 1)
        Xc = X - X.mean()
        gain = (Xc * (M - M.mean())).sum(0) / np.linalg.norm(M - M.mean()) - (Xc * (M2 - M2.mean())).sum(0) / np.linalg.norm(M2 - M2.mean())
        fig = go.Figure(go.Bar(x=nu, y=gain / np.linalg.norm(Xc), marker_color=C1,
                               hovertemplate="nu=%{x:.2f}<br>gain=%{y:.4f}<extra></extra>"))
        fig.update_layout(xaxis_title="filling nu (best model's calibration)", yaxis_title=f"corr. contribution: {names[k]} − {names[k2]}", height=320)
        st.plotly_chart(fig, width="stretch")

# ------------------------------------------------------------------------------------------------- Model Evaluation
elif page == "Model Evaluation":
    st.title("Model Evaluation")
    summ = jload("ensemble_summary.json", {})
    st.markdown("All scores use the **official scorer** (`cascade_hunters.score`). *Synthetic val* (seed 1001) is used for tuning "
                "(temperature, ensemble weight); *synthetic holdout* (seed 3001) and the official *dev* split are never used for any choice. "
                "Synthetic sets are generated with the public forward model from the 86 public cascades and our own seeds.")
    base = {"dev": dict(easy=0.95, medium=0.75, hard=0.85, overall=0.833), "holdout": jload("baseline_scores.json", {}).get("holdout"),
            "val": jload("baseline_scores.json", {}).get("val")}
    rows = []
    for s, v in summ.get("sets", {}).items():
        if "score" not in v:
            continue
        b = base.get(s) or {}
        rows.append(dict(set=s, model="baseline", **{l: b.get(l) for l in ("easy", "medium", "hard", "overall")}))
        rows.append(dict(set=s, model="calibration-aware matcher", **{l: v["score"][l]["near"] for l in ("easy", "medium", "hard")}, overall=v["score"]["overall"]))
    df = pd.DataFrame(rows)
    if len(df):
        fig = go.Figure()
        for m, cc in (("baseline", C2), ("calibration-aware matcher", C1)):
            d = df[df.model == m]
            fig.add_trace(go.Bar(x=[f"{s} / {l}" for s in d.set for l in ("easy", "medium", "hard")],
                                 y=[r[l] for _, r in d.iterrows() for l in ("easy", "medium", "hard")], name=m, marker_color=cc))
        fig.update_layout(barmode="group", yaxis_title="near-hit rate", yaxis_range=[0, 1.05], height=380, bargap=0.25, bargroupgap=0.05)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(df, width="stretch")
    ml = jload("ml_results.json", {})
    if ml:
        st.subheader("Machine-learning models (trained on 3000 synthetic items, seed 2001)")
        r = []
        for m, v in ml.items():
            row = dict(model=m, cv_mae_theta=v["cv_mae_theta"], cv_mae_eps=v["cv_mae_eps"])
            for s in ("val", "holdout", "dev"):
                if s in v:
                    row[f"{s}_overall"] = v[s]["overall"]; row[f"{s}_acc_w"] = v[s]["acc_w"]
                    row[f"{s}_mae_theta"] = v[s]["mae_theta"]; row[f"{s}_mae_eps"] = v[s]["mae_eps"]
            r.append(row)
        st.dataframe(pd.DataFrame(r).round(4), width="stretch")
        m = st.selectbox("w0/w1 confusion matrix of", list(ml))
        s = st.radio("on", ["holdout", "val", "dev"], horizontal=True)
        cm = np.array(ml[m][s]["w_confusion"])
        fig = go.Figure(go.Heatmap(z=cm, x=["0.7", "0.8", "0.9"], y=["0.7", "0.8", "0.9"], colorscale=SEQ["theory"], text=cm, texttemplate="%{text}",
                                   hovertemplate="true %{y} → pred %{x}: %{z}<extra></extra>"))
        fig.update_layout(xaxis_title="predicted w0/w1", yaxis_title="true w0/w1", height=360, width=420)
        st.plotly_chart(fig)
    # matcher prediction vs truth
    s = st.radio("prediction vs truth (matcher)", ["holdout", "val", "dev"], horizontal=True, key="pvt")
    preds = jload(f"predictions_{s}.json", {})
    if preds:
        if s == "dev":
            truth = {k: (v["theta"], v["eps"], v["w0w1"], v["level"]) for k, v in ch.dev_answers().items()}
        else:
            lab = {r["name"]: r for r in theory_table()}
            tr = json.loads((OUT / "synth" / s / "truth.json").read_text())
            truth = {r["id"]: (lab[r["cascade"]]["theta"], lab[r["cascade"]]["eps"], lab[r["cascade"]]["w0w1"], r["level"]) for r in tr}
        rng = np.random.default_rng(0)
        fig = make_subplots(1, 2, subplot_titles=("theta (deg)", "epsilon"))
        for lev, cc in (("easy", C3), ("medium", C1), ("hard", C2)):
            ks = [k for k in preds if truth[k][3] == lev]
            j = lambda n, a: rng.uniform(-a, a, n)
            fig.add_trace(go.Scatter(x=np.array([truth[k][0] for k in ks]) + j(len(ks), 0.003), y=[preds[k]["theta"] for k in ks], mode="markers",
                                     name=lev, marker=dict(size=8, color=cc, line=dict(color="white", width=1)), legendgroup=lev,
                                     text=ks, hovertemplate="%{text}<br>true %{x:.2f} → pred %{y:.3f}<extra></extra>"), 1, 1)
            fig.add_trace(go.Scatter(x=np.array([truth[k][1] for k in ks]) + j(len(ks), 0.15), y=[preds[k]["eps"] for k in ks], mode="markers",
                                     name=lev, marker=dict(size=8, color=cc, line=dict(color="white", width=1)), legendgroup=lev, showlegend=False,
                                     text=ks, hovertemplate="%{text}<br>true %{x:.1f} → pred %{y:.2f}<extra></extra>"), 1, 2)
        fig.update_xaxes(title_text="truth (jittered for visibility)")
        fig.update_yaxes(title_text="prediction")
        fig.update_layout(height=400)
        st.plotly_chart(fig, width="stretch")
        wrong = [dict(id=k, truth=truth[k][:3], pred=(preds[k]["theta"], preds[k]["eps"], preds[k]["w0w1"]), p_near=round(preds[k]["p_near"], 3),
                      level=truth[k][3]) for k in preds if (preds[k]["theta"], preds[k]["eps"], preds[k]["w0w1"]) != truth[k][:3]]
        st.write(f"Non-exact predictions on {s}: {len(wrong)} of {len(preds)}")
        st.dataframe(pd.DataFrame(wrong), width="stretch")
    stress = jload("stress_test.json")
    if stress:
        st.subheader("Stress test beyond the documented levels (distortions x3)")
        st.dataframe(pd.DataFrame(stress).T, width="stretch")

# ----------------------------------------------------------------------------------------- Real Experiment Analysis
elif page == "Real Experiment Analysis":
    st.title("Real Experiment Analysis")
    fits = jload("real/real_fits.json", {})
    if not fits:
        st.warning("Run `python scripts/fit_real.py` first.")
    else:
        rows = []
        for k, v in fits.items():
            e = v["estimate"]; b = v["best"]
            rows.append(dict(sample=k, best_grid=b["name"], corr=round(b["score"], 3), theta_fit=round(e["theta"], 3), theta_sigma=round(e["theta_sigma"], 3),
                             eps_fit=round(e["eps"], 2), eps_sigma=round(e["eps_sigma"], 2), w0w1_fit=round(e["w0w1"], 2),
                             lever_scale=b["scale"], dE0=b["dE0"], gamma_tip=b["gamma_tip"], extra_sigma_E=b["sigma_E"],
                             stretch_lambda=v.get("stretch_fit", {}).get("best", {}).get("stretch"),
                             corr_with_stretch=round(v.get("stretch_fit", {}).get("best", {}).get("score", np.nan), 3),
                             measured_theta=v.get("measured_twist_deg")))
        st.dataframe(pd.DataFrame(rows), width="stretch")
        st.caption("Fitted blind from the spectra; 'measured_theta' is the authors' value, shown only for comparison. "
                   "sigma from a block bootstrap over filling (data noise only, not model error).")
        k = st.selectbox("sample", list(fits))
        mp = OUT / "real" / (k.replace("/", "_") + "_maps.npz")
        if mp.exists():
            d = np.load(mp); o = np.argsort(d["nu"])
            zmax = float(np.percentile(d["X"], 99.5))
            cols = st.columns(3)
            cols[0].plotly_chart(heat(d["E"], d["nu"][o], d["X"][:, o], "exp", "measured (preprocessed)", "nu (fitted)", zmax), width="stretch")
            cols[1].plotly_chart(heat(d["E"], d["nu"][o], d["M"][:, o], "theory", f"best IPT: {fits[k]['best']['name']}", "nu (fitted)", zmax), width="stretch")
            cols[2].plotly_chart(heat(d["E"], d["nu"][o], (d["X"] - d["M"])[:, o], title="residual (measured − theory)", ylab="nu", zmax=zmax / 2, diverging=True), width="stretch")
        v = fits[k]
        mm = pd.DataFrame([v["metrics_exp"], v["metrics_ipt_fit"]], index=["measured", "best IPT"]).T
        q = jload("real/qmc_metrics.json", {})
        if q:
            mm["QMC reference"] = pd.Series(q)
        st.subheader("Cascade features: measured vs best-fit IPT vs QMC")
        st.dataframe(mm.round(3), width="stretch")
        st.subheader("Top-10 grid models")
        st.dataframe(pd.DataFrame(v["top10"]).round(4), width="stretch")
        md = ROOT / "outputs" / "real" / "REPORT.md"
        if md.exists():
            st.markdown(md.read_text(encoding="utf-8"))

# -------------------------------------------------------------------------------------------------- Reproducibility
else:
    st.title("Reproducibility")
    st.code("""python -m venv .venv && .venv/Scripts/pip install -e ext/cascade-hunters -e .   # or: pip install -r requirements.txt
python scripts/download_data.py                    # fresh dataset snapshot -> data/cascade-hunters
python scripts/run_all.py                          # synthetic sets, matcher scores, ML, ensemble, submission, real fits""", language="bash")
    summ = jload("ensemble_summary.json", {})
    st.subheader("Model configuration")
    from cascade_ai import matcher as mt
    st.json(dict(ensemble=summ, matcher=dict(resolution_scales=mt.SCALES, shift_step_meV=mt.SHIFT_STEP, shift_max_meV=mt.SHIFT_MAX,
                                              gate_edges_per_side=5, c_nl_grid="-0.2..0.2 step 0.02", dE0_grid="-1.6..1.6 step 0.4",
                                              gamma_grid="-1.6..1.6 step 0.4", topk_stage2=12, emax_meV=60, smoothing_meV=1.5)))
    for f in ("cascade_ai_test.csv", "cascade_ai_dev.csv", "real_experiments.csv"):
        p = ROOT / "submissions" / f
        if p.exists():
            st.download_button(f"Download {f}", p.read_bytes(), file_name=f, mime="text/csv")
