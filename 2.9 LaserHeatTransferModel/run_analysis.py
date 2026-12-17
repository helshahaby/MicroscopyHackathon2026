"""One-command reproduction of the full Challenge 2.9 analysis.

    python run_analysis.py                    # default 9.2 mW, 10 ms vs 300 us
    python run_analysis.py --power 12 --short-pulse-us 150 --n-mc 5000

Outputs go to outputs/{figures,annotated_frames,results}. Raw data in data/raw are only read.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import data_io, movie_analysis as ma, parameters as prm, radial_model as rm  # noqa: E402
from src import thermal_model as tm, validation as val  # noqa: E402

FIG = ROOT / "outputs" / "figures"
ANN = ROOT / "outputs" / "annotated_frames"
RES = ROOT / "outputs" / "results"

# Validated categorical slots 1-3 (light mode) + text inks.
COL = {"Graphene": "#257de0", "MoSe2 10ms": "#f47230", "MoSe2 300us": "#00b894"}
INK, INK2, GRID, PULSE = "#191919", "#666666", "#e6e6e6", "#efefef"
plt.rcParams.update({
    "font.size": 10.5, "axes.edgecolor": "#8c8c8c", "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlesize": 11.5, "axes.titlecolor": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "savefig.dpi": 200, "figure.dpi": 100, "lines.linewidth": 2.0,
})


def case_color(c):
    if c.substrate == "graphene":
        return COL["Graphene"]
    return COL["MoSe2 10ms"] if c.t_p > 1e-3 else COL["MoSe2 300us"]


def fmt_t(t_s):
    return f"{t_s * 1e3:g} ms" if t_s >= 1e-3 else f"{t_s * 1e6:g} µs"


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def shade_pulse(ax, t_p, scale, label=True):
    ax.axvspan(0, t_p * scale, color=PULSE, zorder=0, lw=0)
    if label:
        ax.text(t_p * scale / 2, 0.985, "laser on", transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=8.5, color=INK2)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--power", type=float, default=None, help="incident (reported) power, mW [default: S1-c/S2-c]")
    ap.add_argument("--long-pulse-ms", type=float, default=None, help="published pulse width, ms [default: 10]")
    ap.add_argument("--short-pulse-us", type=float, default=prm.HYPOTHETICAL_PULSE_MS * 1e3)
    ap.add_argument("--n-mc", type=int, default=20000)
    ap.add_argument("--skip-movies", action="store_true")
    a = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    for d in (FIG, ANN, RES):
        d.mkdir(parents=True, exist_ok=True)

    D = prm.dataset_parameters()
    geo = tm.geometry_from_dataset(D)
    cases = tm.required_cases(D)
    P = a.power if a.power is not None else D["P_inc"].central
    tp_long = (a.long_pulse_ms * 1e-3) if a.long_pulse_ms else cases[0].t_p
    tp_short = a.short_pulse_us * 1e-6
    cases = [tm.Case(f"Graphene {P:g} mW {fmt_t(tp_long)}", "graphene", P, tp_long),
             tm.Case(f"MoSe2 {P:g} mW {fmt_t(tp_long)}", "MoSe2", P, tp_long),
             tm.Case(f"MoSe2 {P:g} mW {fmt_t(tp_short)}", "MoSe2", P, tp_short)]
    T0 = D["T0"].central
    prm.parameter_table().to_csv(RES / "parameters.csv", index=False)

    # ---------------------------------------------------------------- 1. validation
    print("[1/7] validation checks")
    checks = val.run_all_checks(raise_on_fail=True)
    fit = checks["_summary"]["cw_fit"]
    R_lo, R_hi = fit["R_cw_low"], fit["R_cw_high"]

    # ---------------------------------------------------------------- 2. radial study (tau information)
    print("[2/7] radial model study (stretch goal; informs effective tau)")
    t_plot = lambda c: np.unique(np.concatenate([np.linspace(0, 3 * c.t_p + (5e-3 if c.t_p < 1e-3 else 20e-3), 600),
                                                 np.geomspace(1e-8, 3 * c.t_p + 20e-3, 400)]))
    radial = rm.radial_study(geo, D, cases, prm.CW_BENCHMARK.central, t_plot=t_plot)
    rt = radial["table"]
    rt.to_csv(RES / "radial_corner_table.csv", index=False)
    F = {c.name: (rt[f"{c.name}|F_end"].min(), rt[f"{c.name}|F_end"].iloc[0], rt[f"{c.name}|F_end"].max())
         for c in cases}
    tau_lims = {s: tm.tau_limits(s, geo) for s in ("graphene", "MoSe2")}
    tau_ref = {s: tm.tau_reference(s, geo) for s in ("graphene", "MoSe2")}
    tau_radial = {c.name: (tm.tau_eq(c.t_p, min(F[c.name][2], 0.999999)), tm.tau_eq(c.t_p, F[c.name][0])) for c in cases}

    # ---------------------------------------------------------------- 3. Monte Carlo
    print("[3/7] Monte Carlo uncertainty propagation")
    mc_head = tm.monte_carlo(a.n_mc, R_cw_range=(R_lo, R_hi), tau_bounds=tau_radial, D=D, geo=geo, cases=cases)
    mc_full = tm.monte_carlo(a.n_mc, R_cw_range=(R_lo, R_hi), D=D, geo=geo, cases=cases)   # full non-identified tau bracket
    mc_hole = tm.monte_carlo(a.n_mc, R_cw_range=(R_lo, R_hi), tau_bounds=tau_radial, D=D, geo=geo, kappa_mode="all", cases=cases)

    q = lambda x, p: float(np.percentile(x, p))
    rows = []
    for c in cases:
        h, f_, hh = mc_head["cases"][c.name], mc_full["cases"][c.name], mc_hole["cases"][c.name]
        P_abs = np.atleast_1d(h["P_abs_W"])
        rows.append({
            "case": c.name, "substrate": c.substrate, "P_inc_mW": c.P_mW, "pulse_s": c.t_p,
            "E_inc_uJ": c.P_mW * c.t_p * 1e3,
            "A_stack_low": q(h["A_stack"], 0), "A_stack_high": q(h["A_stack"], 100),
            "P_abs_mW_p05": q(P_abs, 5) * 1e3, "P_abs_mW_p50": q(P_abs, 50) * 1e3, "P_abs_mW_p95": q(P_abs, 95) * 1e3,
            "E_abs_uJ_p05": q(h["E_abs_J"], 5) * 1e6, "E_abs_uJ_p50": q(h["E_abs_J"], 50) * 1e6,
            "E_abs_uJ_p95": q(h["E_abs_J"], 95) * 1e6,
            "E_abs_hole_uJ_central": c.P_mW * 1e-3 * tm.roi_fractions(geo)["hole"]
            * tm.lp.sequential_absorptance(D["A_precursor"].central,
                                           D["A_MoSe2"].central if c.substrate == "MoSe2" else D["A_graphene"].central)
            * c.t_p * 1e6,
            "G_uW_per_K_p50": q(h["G_W_per_K"], 50) * 1e6,
            "tau_eff_s_low": tau_radial[c.name][0], "tau_eff_s_high": tau_radial[c.name][1],
            "dT_ss_K_p05": q(h["dT_ss_K"], 5), "dT_ss_K_p50": q(h["dT_ss_K"], 50), "dT_ss_K_p95": q(h["dT_ss_K"], 95),
            "F_end_radial_min": F[c.name][0], "F_end_radial_central": F[c.name][1], "F_end_radial_max": F[c.name][2],
            "T_end_K_p05": T0 + q(h["dT_end_K"], 5), "T_end_K_p50": T0 + q(h["dT_end_K"], 50),
            "T_end_K_p95": T0 + q(h["dT_end_K"], 95),
            "T_end_fast_limit_K_p95": T0 + q(h["dT_ss_K"], 95),
            "T_end_full_bracket_K_p05": T0 + q(f_["dT_end_K"], 5),
            "T_end_full_bracket_K_p95": T0 + q(f_["dT_end_K"], 95),
            "T_end_hole_kappa_K_p05": T0 + q(hh["dT_end_K"], 5), "T_end_hole_kappa_K_p95": T0 + q(hh["dT_end_K"], 95),
            "cooling_rate_K_per_ms_p50": q(h["cooling_rate_K_per_s"], 50) * 1e-3,
            "t_to_10pct_ms_low": tau_radial[c.name][0] * math.log(10) * 1e3,
            "t_to_10pct_ms_high": tau_radial[c.name][1] * math.log(10) * 1e3,
            "thermal_dose_K_ms_p50": q(h["thermal_dose_K_s"], 50) * 1e3,
            "radial_dT_end_hole_mean_K_min": rt[f"{c.name}|dT_end_hole_mean_K"].min(),
            "radial_dT_end_hole_mean_K_central": rt[f"{c.name}|dT_end_hole_mean_K"].iloc[0],
            "radial_dT_end_hole_mean_K_max": rt[f"{c.name}|dT_end_hole_mean_K"].max(),
            "radial_center_minus_hole_edge_K_central": rt[f"{c.name}|dT_end_center_K"].iloc[0]
            - rt[f"{c.name}|dT_end_hole_edge_K"].iloc[0],
            "radial_center_minus_hole_edge_K_min": (rt[f"{c.name}|dT_end_center_K"] - rt[f"{c.name}|dT_end_hole_edge_K"]).min(),
            "radial_center_minus_hole_edge_K_max": (rt[f"{c.name}|dT_end_center_K"] - rt[f"{c.name}|dT_end_hole_edge_K"]).max(),
            "radial_center_minus_beam_edge_K_central": rt[f"{c.name}|dT_end_center_K"].iloc[0]
            - rt[f"{c.name}|dT_end_beam_edge_K"].iloc[0],
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(RES / "cases_summary.csv", index=False)
    r23 = np.atleast_1d(mc_head["cases"][cases[2].name]["dT_end_K"]) / np.atleast_1d(mc_head["cases"][cases[1].name]["dT_end_K"])
    r12 = np.atleast_1d(mc_head["cases"][cases[0].name]["dT_end_K"]) / np.atleast_1d(mc_head["cases"][cases[1].name]["dT_end_K"])

    # Spearman sensitivity (headline MC)
    X = mc_head["inputs"]
    sens = {}
    for c in cases[1:]:
        y = np.atleast_1d(mc_head["cases"][c.name]["dT_end_K"])
        feats = {"A_MoSe2 (absorptance)": X.A_sub["MoSe2"], "A_precursor (absorptance)": X.A_prec,
                 "R_cw (sets G)": X.R_cw, "G transfer factor": X.g_transfer, "tau_eff (sets C)": X.tau[c.name]}
        sens[c.name] = {k: float(stats.spearmanr(v, y)[0]) for k, v in feats.items()}
    y = np.atleast_1d(mc_head["cases"][cases[0].name]["dT_end_K"])
    sens[cases[0].name] = {k: float(stats.spearmanr(v, y)[0]) for k, v in
                           {"A_precursor (absorptance)": X.A_prec, "A_MoSe2 (absorptance)": X.A_sub["MoSe2"],
                            "R_cw (sets G)": X.R_cw, "G transfer factor": X.g_transfer, "kappa (graphene G)": X.kappa,
                            "tau_eff (sets C)": X.tau[cases[0].name]}.items()}

    # central deterministic numbers + numerical check of each required case
    Xc = tm.central_inputs(D, geo=geo)
    Xc.tau = {c.name: math.sqrt(tau_radial[c.name][0] * tau_radial[c.name][1]) for c in cases}
    central = {c.name: tm.evaluate(c, Xc) for c in cases}
    num_check = {}
    for c in cases:
        r = central[c.name]
        t, y = tm.simulate_numerical(r["P_abs_W"], c.t_p, r["C_J_per_K"], r["G_W_per_K"], c.t_p + 10 * r["tau_s"])
        ex = tm.analytic_rise(t, r["P_abs_W"], c.t_p, r["C_J_per_K"], r["G_W_per_K"])
        eb = tm.energy_budget(t, y, r["P_abs_W"], c.t_p, r["C_J_per_K"], r["G_W_per_K"])
        num_check[c.name] = {"max_rel_err_vs_analytic": float(np.abs(y - ex).max() / r["dT_ss_K"]),
                             "energy_rel_residual": eb["rel_residual"], "n_steps": int(len(t))}
    checks["energy_identities"] = val.check_energy_identities(
        {c.name: {k: float(v) for k, v in central[c.name].items()} for c in cases}) if a.power is None and a.long_pulse_ms is None and abs(tp_short - 3e-4) < 1e-12 else {"passed": True, "note": "skipped for custom cases"}

    # ---------------------------------------------------------------- 4. figures: temperature curves
    print("[4/7] figures")
    curves = {}
    for c in cases:
        t_end = c.t_p + (2e-3 if c.t_p < 1e-3 else 20e-3)
        t = np.unique(np.concatenate([np.linspace(0, t_end, 1500), np.geomspace(1e-9, t_end, 800)]))
        E = tm.ensemble_curves(c, mc_head["inputs"], t, n_max=2000)
        curves[c.name] = {"t": t, "p05": np.percentile(E, 5, 0), "p25": np.percentile(E, 25, 0),
                          "p50": np.percentile(E, 50, 0), "p75": np.percentile(E, 75, 0), "p95": np.percentile(E, 95, 0)}
    for i, c in enumerate(cases, 1):
        cv, col = curves[c.name], case_color(c)
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        scale = 1e3
        shade_pulse(ax, c.t_p, scale)
        ax.fill_between(cv["t"] * scale, T0 + cv["p05"], T0 + cv["p95"], color=col, alpha=0.18, lw=0, label="5–95 % range")
        ax.fill_between(cv["t"] * scale, T0 + cv["p25"], T0 + cv["p75"], color=col, alpha=0.35, lw=0, label="25–75 % range")
        ax.plot(cv["t"] * scale, T0 + cv["p50"], color=col, label="median (lumped model)")
        rc = radial["curves"][c.name]
        ax.plot(rc["t"] * scale, T0 + rc["hole_mean"], color=INK, lw=1.4, ls="--",
                label="radial model, hole mean (cross-check)")
        ax.axhline(T0, color=INK2, lw=0.8)
        ax.set_xlim(0, cv["t"][-1] * scale)
        ax.set_xlabel("Elapsed time since laser turn-on (ms)")
        ax.set_ylabel("Temperature (K)")
        row = summary.iloc[i - 1]
        ax.set_title(f"Case {i}: {c.substrate.replace('MoSe2', 'MoSe$_2$')} · {c.P_mW:g} mW · {fmt_t(c.t_p)} pulse   "
                     f"(end of pulse {row.T_end_K_p05:.0f}–{row.T_end_K_p95:.0f} K)", loc="left")
        ax.legend(loc="upper right", fontsize=9)
        fig.tight_layout()
        fig.savefig(FIG / f"fig{i}_case{i}_{c.substrate}_{fmt_t(c.t_p).replace(' ', '').replace('µ', 'u')}.png")
        plt.close(fig)

    # Fig 4 comparison (linear + log time)
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, logx in zip(axs, (False, True)):
        for c in cases:
            cv, col = curves[c.name], case_color(c)
            tt = cv["t"] * 1e3
            m = tt > 0 if logx else slice(None)
            ax.fill_between(tt[m], T0 + cv["p05"][m], T0 + cv["p95"][m], color=col, alpha=0.15, lw=0)
            ax.plot(tt[m], T0 + cv["p50"][m], color=col, label=c.name.replace("MoSe2", "MoSe$_2$").replace(" us", " µs"))
        ax.axvline(tp_short * 1e3, color=COL["MoSe2 300us"], lw=1, ls=":")
        ax.axvline(tp_long * 1e3, color=INK2, lw=1, ls=":")
        ax.axhline(T0, color=INK2, lw=0.8)
        ax.set_xlabel("Elapsed time since laser turn-on (ms)" + (" — log scale" if logx else ""))
        ax.set_ylabel("Temperature (K)")
        if logx:
            ax.set_xscale("log")
            ax.set_xlim(1e-3, 30)
            ax.set_title("Same curves, log time: rise, plateau, cooling", loc="left")
        else:
            ax.set_xlim(0, tp_long * 1e3 + 15)
            ax.set_title("Heating and cooling, median and 5–95 % band", loc="left")
            ax.legend(loc="upper right", fontsize=9)
        ax.text(tp_short * 1e3, 0.02, f" {fmt_t(tp_short)} off", transform=ax.get_xaxis_transform(), fontsize=8.5, color=INK2)
        ax.text(tp_long * 1e3, 0.02, f" {fmt_t(tp_long)} off", transform=ax.get_xaxis_transform(), fontsize=8.5, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_comparison_all_cases.png")
    plt.close(fig)

    # Fig 5 uncertainty: (a) end-of-pulse distributions, (b) non-identifiability in tau
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
    ax = axs[0]
    for k, c in enumerate(cases):
        y = T0 + np.atleast_1d(mc_head["cases"][c.name]["dT_end_K"])
        parts = ax.violinplot(y, positions=[k], widths=0.75, showextrema=False)
        for b in parts["bodies"]:
            b.set_facecolor(case_color(c)); b.set_alpha(0.45); b.set_edgecolor("none")
        p5, p50, p95 = np.percentile(y, [5, 50, 95])
        ax.plot([k, k], [p5, p95], color=INK, lw=1.5)
        ax.plot(k, p50, "o", color=INK, ms=6)
        ax.text(k + 0.08, p50, f"{p50:.0f} K\n[{p5:.0f}–{p95:.0f}]", fontsize=8.8, va="center", color=INK)
        yf = T0 + np.atleast_1d(mc_head["cases"][c.name]["dT_ss_K"])
        ax.plot([k - 0.3, k + 0.3], [np.percentile(yf, 95)] * 2, color=INK2, ls="--", lw=1)
    ax.set_xticks(range(3), [c.name.replace("MoSe2", "MoSe$_2$").replace(" us", " µs").replace(" 9.2 mW", "\n9.2 mW") for c in cases])
    ax.set_ylabel("End-of-pulse temperature (K)")
    ax.set_title("(a) Headline uncertainty (dot = median, bar = 5–95 %)\n      dashed = 95th pct. if heat path were film-limited (fast τ)",
                 loc="left", fontsize=10)
    ax = axs[1]
    taus = np.geomspace(1e-9, 0.05, 400)
    for c in cases[1:]:
        h = mc_head["cases"][c.name]
        lo, mid, hi = (np.percentile(np.atleast_1d(h["dT_ss_K"]), p) for p in (5, 50, 95))
        frac = -np.expm1(-c.t_p / taus)
        ax.fill_between(taus, T0 + lo * frac, T0 + hi * frac, color=case_color(c), alpha=0.2, lw=0)
        ax.plot(taus, T0 + mid * frac, color=case_color(c), label=f"MoSe$_2$ {fmt_t(c.t_p)}")
        a_, b_ = tau_radial[c.name]
        seg = (taus >= a_) & (taus <= b_)
        ax.plot(taus[seg], T0 + mid * frac[seg], color=case_color(c), lw=7, alpha=0.6, solid_capstyle="butt")
    tl = tau_lims["MoSe2"]
    for key, lab in (("tau_film", "film-limited"), ("tau_beam", "beam-scale"), ("tau_window", "window-limited")):
        ax.axvspan(tl[key][1], tl[key][2], color="#8c8c8c", alpha=0.12, lw=0)
        ax.text(math.sqrt(tl[key][1] * tl[key][2]), 0.97, lab, transform=ax.get_xaxis_transform(), ha="center",
                va="top", fontsize=8.5, color=INK2, rotation=0)
    ax.set_xscale("log")
    ax.set_xlabel("Effective thermal time constant τ = C/G (s)")
    ax.set_ylabel("End-of-pulse temperature (K)")
    ax.set_title("(b) τ is not identified by the CW data: end temperature vs τ\n      (thick segment = τ range matching the radial model)",
                 loc="left", fontsize=10)
    ax.legend(loc="center left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig5_uncertainty.png")
    plt.close(fig)

    # Fig 6 sensitivity
    fig, axs = plt.subplots(2, 2, figsize=(12, 8.2))
    ax = axs[0, 0]
    names = list(sens[cases[2].name].keys())
    yy = np.arange(len(names))
    ax.barh(yy + 0.2, [sens[cases[1].name][n] for n in names], height=0.36, color=case_color(cases[1]), label=f"MoSe$_2$ {fmt_t(tp_long)}")
    ax.barh(yy - 0.2, [sens[cases[2].name][n] for n in names], height=0.36, color=case_color(cases[2]), label=f"MoSe$_2$ {fmt_t(tp_short)}")
    ax.set_yticks(yy, names)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("Spearman rank correlation with end-of-pulse ΔT")
    ax.set_title("(a) Which inputs drive the MoSe$_2$ predictions", loc="left")
    ax.legend(loc="lower right", fontsize=9)
    base = {c.name: central[c.name] for c in cases}
    mult = np.geomspace(0.25, 4, 200)
    for ax, label, kind in ((axs[0, 1], "G multiplier (C fixed)", "G"), (axs[1, 0], "C multiplier (G fixed)", "C")):
        for c in cases:
            r = base[c.name]
            G = r["G_W_per_K"] * (mult if kind == "G" else 1.0)
            C = r["C_J_per_K"] * (mult if kind == "C" else 1.0)
            dT = r["P_abs_W"] / G * -np.expm1(-c.t_p * G / C)
            ax.plot(mult, T0 + dT, color=case_color(c), label=c.name.replace("MoSe2", "MoSe$_2$").replace(" us", " µs"))
        ax.set_xscale("log")
        ax.set_xticks([0.25, 0.5, 1, 2, 4], ["0.25×", "0.5×", "1×", "2×", "4×"])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.axvline(1, color=INK2, lw=0.8, ls=":")
        ax.set_xlabel(f"{label}, relative to central")
        ax.set_ylabel("End-of-pulse temperature (K)")
        ax.set_title(f"({'b' if kind == 'G' else 'c'}) Effective {'thermal conductance' if kind == 'G' else 'heat capacity'}", loc="left")
    axs[0, 1].legend(fontsize=9)
    ax = axs[1, 1]
    A = np.linspace(D["A_MoSe2"].low, D["A_MoSe2"].high, 50)
    for c in cases[1:]:
        r = base[c.name]
        Xs = tm.central_inputs(D, geo=geo)
        Xs.tau = Xc.tau
        vals = []
        for a_ in A:
            Xs.A_sub = {"graphene": D["A_graphene"].central, "MoSe2": a_}
            Xs.A_MoSe2_cal = a_
            vals.append(tm.evaluate(c, Xs)["dT_end_K"])
        ax.plot(A * 100, T0 + np.array(vals), color=case_color(c), label=f"MoSe$_2$ {fmt_t(c.t_p)}: A$_{{MoSe_2}}$ in CW calibration and pulse")
        vals2 = []
        for a_ in A:
            Xs.A_sub = {"graphene": D["A_graphene"].central, "MoSe2": a_}
            Xs.A_MoSe2_cal = D["A_MoSe2"].central
            vals2.append(tm.evaluate(c, Xs)["dT_end_K"])
        ax.plot(A * 100, T0 + np.array(vals2), color=case_color(c), ls="--", lw=1.5, label=f"MoSe$_2$ {fmt_t(c.t_p)}: pulse only (calibration fixed)")
    ax.set_xlabel("MoSe$_2$ absorptance at 785 nm (%)")
    ax.set_ylabel("End-of-pulse temperature (K)")
    ax.set_title("(d) Absorptance (partly cancels via the CW calibration)", loc="left")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig6_sensitivity.png")
    plt.close(fig)

    # Fig 7 CW validation
    d = data_io.load_cw_eels()
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    ax = axs[0]
    Pw = d.reported_laser_power_mW.to_numpy(float)
    Ew = d.approx_exciton_A_peak_eV.to_numpy(float) * 1e3
    ax.plot(Pw, Ew, "o", color=COL["MoSe2 10ms"], ms=8, label="digitised EELS A-exciton peak (Fig. S10b)")
    pp = np.linspace(0, Pw.max(), 100)
    ax.plot(pp, fit["intercept_meV"] + fit["slope_meV_per_mW"] * pp, color=INK, lw=1.5,
            label=f"linear fit: {fit['slope_meV_per_mW']:.2f} ± {fit['slope_stderr']:.2f} meV/mW, R² = {fit['r2']:.3f}")
    ax.set_xlabel("Reported CW laser power (mW)")
    ax.set_ylabel("A-exciton peak energy (meV)")
    ax.set_title("(a) CW reference: bare suspended MoSe$_2$, 77 K mount", loc="left")
    ax.legend(fontsize=9, loc="lower left")
    ax.text(0.98, 0.95, f"17 K/mW ⇒ |dE/dT| = {fit['implied_dEdT_meV_per_K']:.2f} meV/K\n(literature "
            f"{fit['dEdT_literature_range'][0]}–{fit['dEdT_literature_range'][1]} meV/K)",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color=INK)
    ax = axs[1]
    ax.fill_between(pp, R_lo * pp, R_hi * pp, color=COL["MoSe2 10ms"], alpha=0.2, lw=0,
                    label=f"R$_{{cw}}$ range from EELS fit: {R_lo:.1f}–{R_hi:.1f} K/mW")
    ax.plot(pp, 17 * pp, color=COL["MoSe2 10ms"], label="calibrated lumped model (fit to 17 K/mW)")
    cwm = rm.RadialModel(rm.RadialSetup("MoSe2", with_precursor=False), geo, D["A_MoSe2"].central, 0, D["A_grid"].central)
    bu = float(cwm.hole_mean(cwm.steady(1e-3)))
    ax.plot(pp, bu * pp, color=INK2, ls="--", lw=1.5, label=f"radial model, bottom-up (no fit): {bu:.0f} K/mW")
    ax.set_ylim(0, R_hi * Pw.max() * 1.4)
    ax.set_xlabel("Reported CW laser power (mW)")
    ax.set_ylabel("Steady-state temperature rise (K)")
    ax.set_title("(b) Steady-state response: what is fitted vs predicted", loc="left")
    ax.legend(fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig7_cw_validation.png")
    plt.close(fig)

    # Fig 8 radial stretch goal
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    ax = axs[0]
    for c in cases:
        rc = radial["curves"][c.name]
        ax.plot(rc["r"] * 1e6, T0 + rc["profile_end"], color=case_color(c), label=c.name.replace("MoSe2", "MoSe$_2$").replace(" us", " µs"))
    ax.axvspan(0, geo.R_hole * 1e6, color=PULSE, lw=0, zorder=0)
    ax.text(geo.R_hole * 1e6 / 2, 0.5, "suspended\nfilm\n(hole)", transform=ax.get_xaxis_transform(), ha="center", fontsize=8.5, color=INK2)
    ax.axvline(math.sqrt(geo.wx * geo.wy) * 1e6, color=INK2, ls=":", lw=1)
    ax.text(math.sqrt(geo.wx * geo.wy) * 1e6, 0.97, " beam 1/e² radius", transform=ax.get_xaxis_transform(), fontsize=8.5, color=INK2, va="top")
    ax.set_xlim(0, 15)
    ax.set_xlabel("Radius from beam centre (µm)")
    ax.set_ylabel("Temperature at end of pulse (K)")
    ax.set_title(f"(a) Radial profile at end of pulse (η = {radial['eta_central']:.3f} fitted to CW)", loc="left")
    ax.legend(fontsize=9)
    ax = axs[1]
    rc = radial["curves"][cases[2].name]
    tt = rc["t"] * 1e3
    for key, ls, lab in (("center", "-", "beam centre"), ("hole_edge", "--", "hole edge (r = 1.25 µm)"),
                         ("beam_edge", ":", "beam 1/e² radius")):
        ax.plot(tt, T0 + rc[key], color=case_color(cases[2]), ls=ls, label=lab)
    shade_pulse(ax, tp_short, 1e3)
    ax.set_xlim(0, 1.5)
    ax.set_xlabel("Elapsed time since laser turn-on (ms)")
    ax.set_ylabel("Temperature (K)")
    ax.set_title(f"(b) MoSe$_2$ {fmt_t(tp_short)}: centre vs edge", loc="left")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG / "fig8_radial_stretch.png")
    plt.close(fig)

    # ---------------------------------------------------------------- 5. movies
    movies = {}
    if not a.skip_movies:
        print("[5/7] movie analysis")
        fig, ax = plt.subplots(figsize=(11, 4))
        for mid, title in (("S1", "Movie S1 · WSe$_x$ on graphene · 9.2 mW"), ("S2", "Movie S2 · WSe$_x$ on MoSe$_2$ · 9.2 mW")):
            r = ma.analyse_movie(mid, 9.2)
            ma.annotate_frame(r, ANN / f"{mid}_{r['substrate']}_9p2mW_annotated.png", title)
            import cv2
            img = cv2.cvtColor(r["_img"], cv2.COLOR_GRAY2BGR)
            x, y, w, h = r["roi_px"]
            cv2.rectangle(img, (x, y), (x + w, y + h), (48, 114, 244), 2)
            cv2.imwrite(str(ANN / f"{mid}_frame{r['representative_frame']:03d}_9p2mW_roi.png"), img)
            movies[mid] = r
            col = COL["Graphene"] if mid == "S1" else COL["MoSe2 10ms"]
            ax.plot(np.arange(r["n_frames"]), r["fringe_index"], color=col, lw=1.4, label=f"{mid} ({r['substrate']})")
            ax.axvspan(min(r["frames_at_power"]), max(r["frames_at_power"]) + 1, color=PULSE, lw=0, zorder=0)
        ax.text(78, 0.97, "9.2 mW block\n(frames 76–80)", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8.5, color=INK2)
        ax.set_xlabel("Frame index (zero-based; 4 frames/s; one frame per pulse)")
        ax.set_ylabel("Mean fringe coherence")
        ax.set_title("Diagnostic: whole-field fringe coherence vs frame — dominated by imaging conditions, not a thermometer", loc="left", fontsize=10)
        ax.legend(fontsize=9)
        fig.tight_layout()
        fig.savefig(FIG / "fig9_movie_fringe_index.png")
        plt.close(fig)

    # ---------------------------------------------------------------- 6. write results
    print("[6/7] writing results")
    out = {
        "cases": {c.name: {"central_deterministic": {k: float(v) for k, v in central[c.name].items()},
                           "numerical_check": num_check[c.name]} for c in cases},
        "roi_fractions": tm.roi_fractions(geo), "geometry": vars(geo),
        "tau_limits_s": tau_lims, "tau_prior_full_bracket_s": tau_ref, "tau_eff_radial_s": tau_radial,
        "kappa": tm.kappa_limits(geo), "radial_F_end": F, "radial_eta_central": radial["eta_central"],
        "radial_eta_range": (float(rt.eta.min()), float(rt.eta.max())),
        "ratio_T300_over_T10ms_dT": {"p05": q(r23, 5), "p50": q(r23, 50), "p95": q(r23, 95)},
        "ratio_graphene_over_MoSe2_10ms_dT": {"p05": q(r12, 5), "p50": q(r12, 50), "p95": q(r12, 95)},
        "spearman_sensitivity": sens, "cw_fit": fit, "n_mc": a.n_mc,
    }
    (RES / "model_results.json").write_text(json.dumps(to_jsonable(out), indent=2))
    (RES / "validation.json").write_text(json.dumps(to_jsonable(checks), indent=2))
    if movies:
        (RES / "movie_analysis.json").write_text(json.dumps(to_jsonable(
            {k: {kk: vv for kk, vv in v.items() if kk not in ("fringe_index", "power_by_frame")} for k, v in movies.items()}), indent=2))
    tab = ["| Case | Power | Pulse width | Absorbed power (footprint ROI) | Absorbed energy | ΔT_ss (5–95 %) | End temperature (5–95 %, median) |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for _, r in summary.iterrows():
        tab.append(f"| {r.substrate} | {r.P_inc_mW:g} mW | {fmt_t(r.pulse_s)} | {r.P_abs_mW_p05:.2f}–{r.P_abs_mW_p95:.2f} mW | "
                   f"{r.E_abs_uJ_p05:.3g}–{r.E_abs_uJ_p95:.3g} µJ | {r.dT_ss_K_p05:.0f}–{r.dT_ss_K_p95:.0f} K | "
                   f"{r.T_end_K_p05:.0f}–{r.T_end_K_p95:.0f} K ({r.T_end_K_p50:.0f} K) |")
    (RES / "summary_table.md").write_text("\n".join(tab) + "\n", encoding="utf-8")

    # ---------------------------------------------------------------- 7. console summary
    print("[7/7] done\n")
    print("\n".join(tab))
    print(f"\nT(300us)/T(10ms) rise ratio (median, 5-95%): {out['ratio_T300_over_T10ms_dT']}")
    print(f"validation: all passed = {all(v.get('passed', True) for k, v in checks.items() if not k.startswith('_'))}")
    return out


if __name__ == "__main__":
    main()
