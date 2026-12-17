"""Automated checks: zero power, CW reference, energy conservation, numerical stability,
laser-profile integrals and the radial solver.

Each check returns a dict with ``passed`` (bool) plus diagnostic numbers.
``run_all_checks`` raises AssertionError if any check fails.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats

from . import data_io
from . import laser_profile as lp
from . import parameters as prm
from . import radial_model as rm
from . import thermal_model as tm


# --------------------------------------------------------------------------------------
# CW reference analysis (EELS exciton shift vs CW power)
# --------------------------------------------------------------------------------------

def cw_eels_fit() -> dict:
    """Linear fit of the digitised A-exciton peak energy vs reported CW power.

    The CSV holds peak *energies*, not temperatures. Converting to temperature requires
    an exciton thermometer (dE/dT) that is NOT in the dataset; the published analysis
    (Note S1) arrived at ~17 K/mW. Here we (i) test linearity, (ii) compute the dE/dT that
    17 K/mW implies and compare it with the literature range (independent cross-check),
    (iii) derive a data-driven uncertainty range for R_cw from the slope uncertainty.
    """
    d = data_io.load_cw_eels()
    P = d.reported_laser_power_mW.to_numpy(float)
    E = d.approx_exciton_A_peak_eV.to_numpy(float) * 1e3   # meV
    full = stats.linregress(P, E)
    n = len(P)
    tcrit = stats.t.ppf(0.975, n - 2)
    rel_ci = tcrit * full.stderr / abs(full.slope)
    low_mask = P <= prm.dataset_parameters()["P_inc"].central * 1.5   # 0 .. 13.5 mW
    low = stats.linregress(P[low_mask], E[low_mask])
    quad = np.polyfit(P, E, 2)
    R0 = prm.CW_BENCHMARK.central
    implied_dEdT = abs(full.slope) / R0                       # meV/K
    # R_cw range: benchmark scaled by the slope CI, extended to include the low-power-subset slope.
    R_lo = min(R0 * (1 - rel_ci), R0 * abs(low.slope) / abs(full.slope))
    R_hi = R0 * (1 + rel_ci)
    lit = prm.DEDT_LITERATURE
    return {
        "n_points": n, "mount_T_K": float(d.mount_temperature_K.iloc[0]),
        "slope_meV_per_mW": full.slope, "slope_stderr": full.stderr, "intercept_meV": full.intercept,
        "r2": full.rvalue ** 2, "slope_rel_ci95": rel_ci,
        "slope_low_power_meV_per_mW": low.slope, "quadratic_coeff_meV_per_mW2": quad[0],
        "residuals_meV": (E - (full.intercept + full.slope * P)).tolist(),
        "R_cw_benchmark_K_per_mW": R0, "R_cw_low": R_lo, "R_cw_high": R_hi,
        "implied_dEdT_meV_per_K": implied_dEdT,
        "dEdT_literature_range": (lit.low, lit.high),
        "implied_dEdT_within_literature": lit.low <= implied_dEdT <= lit.high,
        "max_cw_dT_K_at_benchmark": R0 * P.max(),
    }


# --------------------------------------------------------------------------------------
# Individual checks
# --------------------------------------------------------------------------------------

def check_zero_power(C=5e-11, G=3e-6, t_p=10e-3) -> dict:
    t_a = np.linspace(0, 5 * t_p, 2001)
    a = tm.analytic_rise(t_a, 0.0, t_p, C, G)
    t_n, n = tm.simulate_numerical(0.0, t_p, C, G, 5 * t_p)
    geo = tm.geometry_from_dataset()
    m = rm.RadialModel(rm.RadialSetup("MoSe2"), geo, 0.06, 0.05, 2e-4)
    r = m.pulse(np.array([1e-6, t_p, 2 * t_p]), t_p, P_inc=0.0)
    worst = max(np.abs(a).max(), np.abs(n).max(), np.abs(r).max())
    return {"passed": bool(worst == 0.0 or worst < 1e-12), "max_abs_dT_K": float(worst),
            "note": "P_inc = 0 -> T stays at T0 = 298 K in analytic, numerical and radial solvers"}


def check_numerical_vs_analytic(cases=((8.5e-4, 0.3e-3), (8.5e-4, 10e-3)),
                                taus=(2e-8, 3e-6, 4e-4, 1.5e-2), G=3e-6) -> dict:
    """Implicit ODE solution vs exact formula for both pulse widths across the tau bracket."""
    worst = 0.0
    details = []
    for P_abs, t_p in cases:
        for tau in taus:
            C = G * tau
            t, y = tm.simulate_numerical(P_abs, t_p, C, G, t_p + 5 * max(tau, t_p))
            ex = tm.analytic_rise(t, P_abs, t_p, C, G)
            err = np.abs(y - ex).max() / (P_abs / G)
            worst = max(worst, err)
            details.append({"t_p": t_p, "tau": tau, "max_rel_err": float(err),
                            "min_dT": float(y.min()), "overshoot": float(y.max() - P_abs / G)})
    stable = all(d["min_dT"] > -1e-6 * (8.5e-4 / G) and d["overshoot"] < 1e-6 * (8.5e-4 / G) for d in details)
    return {"passed": bool(worst < 1e-4 and stable), "max_rel_err": float(worst), "no_overshoot_or_negative": stable,
            "details": details}


def check_timestep_convergence(P_abs=8.5e-4, t_p=0.3e-3, tau=4e-4, G=3e-6) -> dict:
    """Error must fall as the imposed max step is refined (t_p/50 -> t_p/1600)."""
    C = G * tau
    errs = []
    for div in (50, 200, 800, 1600):
        t, y = tm.simulate_numerical(P_abs, t_p, C, G, 3 * t_p, max_step=t_p / div, rtol=1e-6, atol=1e-9)
        errs.append(float(np.abs(y - tm.analytic_rise(t, P_abs, t_p, C, G)).max() / (P_abs / G)))
    return {"passed": bool(errs[-1] <= errs[0] + 1e-12 and errs[-1] < 1e-4), "rel_err_by_step": errs,
            "steps": ["t_p/50", "t_p/200", "t_p/800", "t_p/1600"]}


def check_energy_conservation(P_abs=8.5e-4, G=3e-6) -> dict:
    out = []
    for t_p in (0.3e-3, 10e-3):
        for tau in (3e-6, 4e-4, 5e-3):
            C = G * tau
            t, y = tm.simulate_numerical(P_abs, t_p, C, G, 2 * t_p)
            eb = tm.energy_budget(t, y, P_abs, t_p, C, G)
            out.append({"t_p": t_p, "tau": tau, **eb})
    worst = max(abs(o["rel_residual"]) for o in out)
    return {"passed": bool(worst < 1e-3), "max_rel_residual": float(worst), "details": out,
            "note": "absorbed energy = stored (C dT_end) + conducted (G int dT dt) at end of pulse"}


def check_steady_state_limit(P_abs=8.5e-4, C=5e-11, G=3e-6) -> dict:
    tau = C / G
    dT = tm.analytic_rise(np.array([50 * tau]), P_abs, 100 * tau, C, G)[0]
    return {"passed": bool(abs(dT - P_abs / G) / (P_abs / G) < 1e-12), "dT_long_pulse": float(dT),
            "P_over_G": P_abs / G}


def check_energy_identities(cases_eval: dict) -> dict:
    """E_abs = P_abs t_p and E_inc = P t_p for the three required cases; ratio 10ms/300us = 33.3."""
    ok = True
    rows = {}
    cases = {c.name: c for c in tm.required_cases()}
    for name, r in cases_eval.items():
        c = cases[name]
        ok &= math.isclose(r["E_abs_J"], r["P_abs_W"] * c.t_p, rel_tol=1e-12)
        ok &= math.isclose(r["E_inc_J"], c.P_mW * 1e-3 * c.t_p, rel_tol=1e-12)
        ok &= r["P_abs_W"] < c.P_mW * 1e-3          # absorbed power never exceeds incident
        rows[name] = {"E_inc_J": r["E_inc_J"], "E_abs_J": r["E_abs_J"],
                      "absorbed_fraction": r["P_abs_W"] / (c.P_mW * 1e-3)}
    names = list(cases_eval)
    ratio = cases_eval[names[1]]["E_abs_J"] / cases_eval[names[2]]["E_abs_J"]
    ok &= abs(ratio - 10.0 / 0.3) < 1e-9
    return {"passed": bool(ok), "E_abs_ratio_10ms_over_300us": ratio, "cases": rows}


def check_cw_calibration(fit: dict) -> dict:
    """The calibrated lumped model must reproduce R_cw for bare MoSe2 (by construction —
    this is the FIT, reported as such) and the independent cross-checks must hold."""
    D = prm.dataset_parameters()
    geo = tm.geometry_from_dataset(D)
    f = tm.roi_fractions(geo)["footprint"]
    A_bare = lp.stack_absorptance(D["A_MoSe2"].central, 0.0, D["A_grid"].central, geo.web_frac)
    G = tm.calibrate_G(fit["R_cw_benchmark_K_per_mW"], f, A_bare)
    P = 1e-3
    model_K_per_mW = lp.absorbed_power(P, f, A_bare) / G
    # Plausibility: G in the hole-limited picture implies k_MoSe2 (G_hole = 8 pi k t, mean-T form)
    f_h = tm.roi_fractions(geo)["hole"]
    G_hole = tm.calibrate_G(fit["R_cw_benchmark_K_per_mW"], f_h, D["A_MoSe2"].central)
    k_implied = G_hole / (8 * math.pi * prm.LITERATURE["t_MoSe2"].central * 1e-9)
    return {
        "passed": bool(abs(model_K_per_mW - fit["R_cw_benchmark_K_per_mW"]) < 1e-9 and fit["r2"] > 0.95),
        "fitted_quantity": "G_eff (bare MoSe2) fitted to R_cw = 17 K/mW of reported power",
        "G_bare_W_per_K": G, "model_K_per_mW": model_K_per_mW, "eels_linear_r2": fit["r2"],
        "implied_dEdT_meV_per_K": fit["implied_dEdT_meV_per_K"],
        "implied_dEdT_within_literature": fit["implied_dEdT_within_literature"],
        "k_MoSe2_implied_if_hole_limited_W_per_mK": k_implied,
        "k_MoSe2_literature_range": (prm.LITERATURE["k_MoSe2"].low, prm.LITERATURE["k_MoSe2"].high),
    }


def check_laser_profile() -> dict:
    D = prm.dataset_parameters()
    wx, wy = D["wx"].central, D["wy"].central
    f1 = lp.power_fraction_ellipse(wx, wy, wx, wy)
    f_big = lp.power_fraction_ellipse(6 * wx, 6 * wy, wx, wy)
    # circular beam in circular ROI: 1 - exp(-2 R^2 / w^2)
    f_c = lp.power_fraction_ellipse(1.25, 1.25, 4.0, 4.0)
    err = max(abs(f1 - (1 - math.exp(-2))), abs(f_big - 1.0), abs(f_c - (1 - math.exp(-2 * 1.25 ** 2 / 16))))
    seq = lp.sequential_absorptance(0.05, 0.06)
    return {"passed": bool(err < 1e-9 and abs(seq - (1 - 0.95 * 0.94)) < 1e-15), "max_abs_err": err,
            "fraction_footprint": f1, "fraction_whole_plane": f_big}


def check_radial_solver() -> dict:
    """(a) eigen-solution at long time equals the direct steady solve; (b) uniform heating of
    a clamped disc reproduces the analytic mean rise q R^2 / (8 K)."""
    geo = tm.geometry_from_dataset()
    m = rm.RadialModel(rm.RadialSetup("MoSe2"), geo, 0.06, 0.05, 2e-4)
    ss = m.steady(1e-3)
    late = m.step(np.array([50.0 / m.lam[0]]), 1e-3)[0]
    err_ss = float(np.abs(late - ss).max() / ss.max())
    # analytic disc test using the same finite-volume operator
    K, R, q = 2.6e-8, 1.25e-6, 1.0e3
    g2 = tm.Geometry(wx=1.0, wy=1.0, R_hole=R, pitch=4.5e-6, open_frac=0.24, t_SiNx=0.0, R_window=R * 1.000001)
    edges = np.linspace(0, R, 401)
    rc = 0.5 * (edges[1:] + edges[:-1])
    n = len(rc)
    Lm = np.zeros((n, n))
    for i in range(n - 1):
        rf = edges[i + 1]
        R1 = math.log(rf / rc[i]) / (2 * math.pi * K) if rc[i] > 0 else 0.0
        R2 = math.log(rc[i + 1] / rf) / (2 * math.pi * K)
        g = 1 / (R1 + R2)
        Lm[i, i] += g; Lm[i + 1, i + 1] += g; Lm[i, i + 1] -= g; Lm[i + 1, i] -= g
    Lm[-1, -1] += 2 * math.pi * K / math.log(edges[-1] / rc[-1])
    area = math.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    T = np.linalg.solve(Lm, q * area)
    mean = (T * area).sum() / area.sum()
    err_disc = abs(mean - q * R ** 2 / (8 * K)) / (q * R ** 2 / (8 * K))
    return {"passed": bool(err_ss < 1e-6 and err_disc < 1e-3), "steady_state_rel_err": err_ss,
            "uniform_disc_rel_err": float(err_disc)}


def run_all_checks(cases_eval: dict | None = None, raise_on_fail: bool = True) -> dict:
    fit = cw_eels_fit()
    res = {
        "zero_power": check_zero_power(),
        "cw_calibration": check_cw_calibration(fit),
        "numerical_vs_analytic": check_numerical_vs_analytic(),
        "timestep_convergence": check_timestep_convergence(),
        "energy_conservation": check_energy_conservation(),
        "steady_state_limit": check_steady_state_limit(),
        "laser_profile": check_laser_profile(),
        "radial_solver": check_radial_solver(),
    }
    if cases_eval is not None:
        res["energy_identities"] = check_energy_identities(cases_eval)
    failed = [k for k, v in res.items() if not v["passed"]]
    res["_summary"] = {"all_passed": not failed, "failed": failed, "cw_fit": fit}
    if failed and raise_on_fail:
        raise AssertionError(f"validation failed: {failed}")
    return res
