"""Lumped (one-temperature) heat balance for a laser pulse in the TEM.

    C dDT/dt = P_abs(t) - G DT,      DT = T - T0,     tau = C / G

Rectangular pulse of absorbed power P_abs and width t_p, starting at t = 0:

    DT(t) = DT_inf (1 - exp(-t/tau))                     0 <= t <= t_p
    DT(t) = DT(t_p) exp(-(t - t_p)/tau)                  t > t_p
    DT_inf = P_abs / G

Calibration strategy (see report §6):
  * G is fixed by the CW bare-MoSe2 benchmark (R_cw ~ 17 K/mW of *reported* power):
        G_bare = f_ROI * A_bare / R_cw
    Because the same laser, beam and grid geometry are assumed, f_ROI and the unknown
    laser-to-specimen transmission cancel in all MoSe2 predictions.
  * C (equivalently tau) is NOT identified by any steady-state measurement. It is
    bracketed by two physical limits derived from literature properties:
        tau_film   — heat confined to the suspended film over one grid hole (cold SiNx rim)
        tau_window — whole SiNx window heats (first eigenmode of the 0.5 mm window)
    and all pulse results are reported conditional on / marginalised over that bracket.
  * Graphene has no thermal calibration. Its conductance is scaled from the MoSe2 value
    by kappa = (sheet conductance with graphene)/(with MoSe2), bounded by the two
    heat-path limits above.

All internal quantities are SI (W, J, K, s, m).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import jn_zeros

from . import laser_profile as lp
from . import parameters as prm

J01 = float(jn_zeros(0, 1)[0])  # 2.405, first zero of J0 (fundamental mode of a clamped disc)


# ======================================================================================
# 1. Core ODE: analytic and numerical solutions
# ======================================================================================

def pulse_power(t, P_abs, t_p):
    """Rectangular absorbed-power waveform [W]."""
    t = np.asarray(t, dtype=float)
    return np.where((t >= 0.0) & (t < t_p), P_abs, 0.0)


def analytic_rise(t, P_abs, t_p, C, G):
    """Exact DT(t) [K] for a single rectangular pulse starting at t = 0 from DT = 0."""
    t = np.asarray(t, dtype=float)
    tau = C / G
    dT_inf = P_abs / G
    dT_end = dT_inf * -np.expm1(-t_p / tau)
    heating = dT_inf * -np.expm1(-np.clip(t, 0.0, None) / tau)
    cooling = dT_end * np.exp(-np.clip(t - t_p, 0.0, None) / tau)
    return np.where(t < 0, 0.0, np.where(t <= t_p, heating, cooling))


def time_grid(t_p, t_end, n=4000):
    """Time grid resolving both the rise (log-spaced from 1 ns) and the cooling after t_p."""
    t_on = np.unique(np.concatenate([[0.0], np.geomspace(1e-9, t_p, n // 2)]))
    t_off = t_p + np.concatenate([[0.0], np.geomspace(1e-9, max(t_end - t_p, 1e-9), n // 2)])
    lin = np.linspace(0.0, t_end, n)
    return np.unique(np.concatenate([t_on, t_off, lin]))


def simulate_numerical(P_abs, t_p, C, G, t_end, max_step=None, rtol=1e-9, atol=1e-12, method="Radau"):
    """Integrate the ODE numerically (independent of the analytic formula).

    The pulse edges are discontinuities in the forcing, so the integration is split into
    a pulse-on and a pulse-off segment; ``max_step`` (default t_p/1000, i.e. 0.3 µs for the
    300 µs pulse) forces the step size to resolve the pulse even when tau >> t_p. An
    implicit (Radau/BDF) method is used because tau can be as short as tens of ns.
    Returns (t, DT).
    """
    max_step = max_step or t_p / 1000.0
    rhs_on = lambda t, y: [(P_abs - G * y[0]) / C]
    rhs_off = lambda t, y: [(-G * y[0]) / C]
    jac = lambda t, y: [[-G / C]]
    grid = time_grid(t_p, t_end)
    t1 = grid[grid <= t_p]
    s1 = solve_ivp(rhs_on, (0.0, t_p), [0.0], method=method, t_eval=t1, max_step=max_step,
                   rtol=rtol, atol=atol, jac=jac)
    t2 = grid[grid >= t_p]
    s2 = solve_ivp(rhs_off, (t_p, t_end), [s1.y[0, -1]], method=method, t_eval=t2,
                   max_step=max(max_step, (t_end - t_p) / 2000.0), rtol=rtol, atol=atol, jac=jac)
    if not (s1.success and s2.success):
        raise RuntimeError("ODE integration failed")
    t = np.concatenate([s1.t, s2.t[1:]])
    y = np.concatenate([s1.y[0], s2.y[0, 1:]])
    return t, y


def energy_budget(t, dT, P_abs, t_p, C, G):
    """Energy terms up to the end of the pulse: absorbed = stored + conducted away."""
    m = t <= t_p
    E_abs = P_abs * t_p
    E_stored = C * dT[m][-1]
    E_lost = G * np.trapezoid(dT[m], t[m])
    return {"E_abs_J": E_abs, "E_stored_J": E_stored, "E_conducted_J": E_lost,
            "rel_residual": (E_abs - E_stored - E_lost) / E_abs if E_abs > 0 else 0.0}


# ======================================================================================
# 2. Geometry, absorbed power and calibration
# ======================================================================================

@dataclass
class Geometry:
    wx: float           # m
    wy: float           # m
    R_hole: float       # m
    pitch: float        # m
    open_frac: float    # -
    t_SiNx: float       # m
    R_window: float     # m (half the window width)

    @property
    def web_frac(self) -> float:
        return 1.0 - self.open_frac


def geometry_from_dataset(D=None, wx=None, wy=None) -> Geometry:
    D = D or prm.dataset_parameters()
    return Geometry(
        wx=(wx or D["wx"].central) * 1e-6,
        wy=(wy or D["wy"].central) * 1e-6,
        R_hole=0.5 * D["hole_d"].central * 1e-6,
        pitch=D["hole_pitch"].central * 1e-6,
        open_frac=prm.open_fraction(D["hole_d"].central, D["hole_pitch"].central),
        t_SiNx=D["t_SiNx"].central * 1e-9,
        R_window=0.5 * D["window_w"].central * 1e-3,
    )


def roi_fractions(geo: Geometry) -> dict:
    """Beam power fractions in the two ROIs used in the analysis.

    * ``footprint`` (primary): the beam's own 1/e^2 ellipse (semi-axes wx, wy), the
      region that receives most of the energy. Analytic value 1 - e^-2 = 0.8647.
    * ``hole``: one 2.5 µm suspended-film hole centred on the beam (the imaged region),
      treated as the special elliptical ROI a = b = R_hole.
    """
    f_fp_num = lp.power_fraction_ellipse(geo.wx, geo.wy, geo.wx, geo.wy)
    return {
        "footprint": f_fp_num,
        "footprint_analytic": lp.power_fraction_beam_ellipse(1.0),
        "hole": lp.power_fraction_ellipse(geo.R_hole, geo.R_hole, geo.wx, geo.wy),
    }


def stack_absorptances(A_sub, A_prec, A_grid, web_frac):
    """Absorptance of (i) the precursor/substrate stack and (ii) the bare substrate,
    area-averaged over the beam footprint (film over holes + film on SiNx web)."""
    return {
        "stack": lp.stack_absorptance(A_sub, A_prec, A_grid, web_frac),
        "bare": lp.stack_absorptance(A_sub, 0.0, A_grid, web_frac),
    }


def calibrate_G(R_cw_K_per_mW, f_roi, A_bare):
    """Effective conductance [W/K] from the CW benchmark: R = f A / G  =>  G = f A / R."""
    R_K_per_W = R_cw_K_per_mW * 1e3
    return f_roi * A_bare / R_K_per_W


# ======================================================================================
# 3. Physical brackets for tau and for the graphene/MoSe2 conductance ratio
# ======================================================================================

def sheet_conductance(k, t_nm):
    """In-plane sheet conductance K = k t [W/K] for a film of thickness t (nm)."""
    return k * t_nm * 1e-9


def sinx_sheet_conductance(k_SiNx, geo: Geometry):
    """Effective K of the perforated SiNx membrane (2-D Maxwell–Garnett: (1-phi)/(1+phi))."""
    phi = geo.open_frac
    return k_SiNx * geo.t_SiNx * (1.0 - phi) / (1.0 + phi)


def film_props(substrate, L):
    """(K, c_areal) of the substrate + precursor film for literature dict L (Parameters)."""
    v = lambda k: L[k] if isinstance(L[k], (int, float)) else L[k].central
    if substrate == "graphene":
        K_s = sheet_conductance(v("k_graphene"), v("t_graphene"))
        c_s = v("cv_graphene") * v("t_graphene") * 1e-9
    elif substrate == "MoSe2":
        K_s = sheet_conductance(v("k_MoSe2"), v("t_MoSe2"))
        c_s = v("cv_MoSe2") * v("t_MoSe2") * 1e-9
    else:
        raise ValueError(substrate)
    K_p = sheet_conductance(v("k_prec"), v("t_prec"))
    c_p = v("cv_prec") * v("t_prec") * 1e-9
    return K_s + K_p, c_s + c_p


def _corners(L, keys):
    """Yield literature dicts at every low/high corner of the named parameters."""
    import itertools

    for combo in itertools.product(*[(L[k].low, L[k].high) for k in keys]):
        d = {k: (L[k].central) for k in L}
        d.update(dict(zip(keys, combo)))
        yield d


def tau_limits(substrate, geo: Geometry, L=None) -> dict:
    """Fundamental-mode thermal time constants of the two physical heat-path limits.

    tau_film   = c_film R_hole^2 / (j01^2 K_film)        suspended film, rim clamped at T0
    tau_window = c_mem R_win^2 / (j01^2 K_mem)            whole SiNx window, frame at T0
    tau_beam   = c_mem w^2 / (j01^2 K_mem)                beam-scale diffusion time (info)

    Each returned as (central, min, max) over the literature/assumption corners.
    """
    L = L or prm.LITERATURE

    def film(d):
        K, c = film_props(substrate, d)
        return c * geo.R_hole ** 2 / (J01 ** 2 * K)

    def membrane(d, R):
        K_f, c_f = film_props(substrate, d)
        K = sinx_sheet_conductance(d["k_SiNx"], geo) + K_f
        c = d["cv_SiNx"] * geo.t_SiNx * geo.web_frac + c_f
        return c * R ** 2 / (J01 ** 2 * K)

    sub_keys = ["k_graphene", "cv_graphene"] if substrate == "graphene" else ["k_MoSe2", "cv_MoSe2"]
    fk = sub_keys + ["k_prec", "t_prec", "cv_prec"]
    mk = ["k_SiNx", "cv_SiNx"] + sub_keys
    centr = {k: L[k].central for k in L}
    w_eq = math.sqrt(geo.wx * geo.wy)
    out = {}
    vals = [film(d) for d in _corners(L, fk)]
    out["tau_film"] = (film(centr), min(vals), max(vals))
    vals = [membrane(d, geo.R_window) for d in _corners(L, mk)]
    out["tau_window"] = (membrane(centr, geo.R_window), min(vals), max(vals))
    vals = [membrane(d, w_eq) for d in _corners(L, mk)]
    out["tau_beam"] = (membrane(centr, w_eq), min(vals), max(vals))
    return out


def kappa_limits(geo: Geometry, L=None) -> dict:
    """Ratio kappa = G(graphene stack) / G(MoSe2 stack) for the same geometry.

    G scales with the in-plane sheet conductance of the heat path:
      membrane-limited: kappa = (K_SiNx + K_gr + K_p) / (K_SiNx + K_Mo + K_p)   (small)
      hole-limited:     kappa = (K_gr + K_p) / (K_Mo + K_p)                     (large)
    Lower bound: membrane path with low k_gr, high k_SiNx, high k_MoSe2.
    Upper bound: hole path with high k_gr, low k_MoSe2. Central: geometric mean.
    """
    L = L or prm.LITERATURE

    def ratio(d, membrane):
        K_gr, _ = film_props("graphene", d)
        K_mo, _ = film_props("MoSe2", d)
        K_S = sinx_sheet_conductance(d["k_SiNx"], geo) if membrane else 0.0
        return (K_S + K_gr) / (K_S + K_mo)

    keys = ["k_graphene", "k_MoSe2", "k_SiNx", "k_prec", "t_prec"]
    mem = [ratio(d, True) for d in _corners(L, keys)]
    hole = [ratio(d, False) for d in _corners(L, keys)]
    centr = {k: L[k].central for k in L}
    # Default prior = membrane-limited range: >80 % of the absorbed power lands on
    # SiNx-supported film and the SiNx dominates heat capacity (confirmed by the radial
    # model). The hole-limited range is kept as an explicit sensitivity scenario.
    return {"kappa_low": min(mem), "kappa_high": max(mem), "kappa_central": ratio(centr, True),
            "kappa_hole_low": min(hole), "kappa_hole_high": max(hole), "kappa_hole_central": ratio(centr, False),
            "kappa_all_low": min(mem), "kappa_all_high": max(hole)}


# ======================================================================================
# 4. Case evaluation and uncertainty propagation
# ======================================================================================

@dataclass
class Case:
    name: str
    substrate: str      # "graphene" | "MoSe2"
    P_mW: float         # incident (reported) power
    t_p: float          # s


def required_cases(D=None) -> list[Case]:
    """The three challenge cases; power and the published pulse width come from S1-c/S2-c."""
    D = D or prm.dataset_parameters()
    P = D["P_inc"].central
    tp = D["tp_published"].central * 1e-3
    return [
        Case(f"Graphene {P:g} mW {tp * 1e3:g} ms", "graphene", P, tp),
        Case(f"MoSe2 {P:g} mW {tp * 1e3:g} ms", "MoSe2", P, tp),
        Case(f"MoSe2 {P:g} mW {prm.HYPOTHETICAL_PULSE_MS * 1e3:g} µs", "MoSe2", P, prm.HYPOTHETICAL_PULSE_MS * 1e-3),
    ]


@dataclass
class Inputs:
    """One realisation of all uncertain inputs (central values by default)."""
    A_sub: dict          # substrate -> absorptance
    A_MoSe2_cal: float   # MoSe2 absorptance used in the CW calibration (same draw as A_sub['MoSe2'])
    A_prec: float
    A_grid: float
    R_cw: float          # K/mW
    g_transfer: float
    kappa: float
    tau: dict            # substrate -> tau [s]
    f_roi: float
    web_frac: float


def evaluate(case: Case, X: Inputs) -> dict:
    """All derived quantities for one case and one input realisation (vectorisable)."""
    ab_cal = lp.stack_absorptance(X.A_MoSe2_cal, 0.0, X.A_grid, X.web_frac)
    G_bare = calibrate_G(X.R_cw, X.f_roi, ab_cal)
    G_mo_stack = G_bare * X.g_transfer
    G = G_mo_stack * (X.kappa if case.substrate == "graphene" else 1.0)
    A = lp.stack_absorptance(X.A_sub[case.substrate], X.A_prec, X.A_grid, X.web_frac)
    P_abs = lp.absorbed_power(case.P_mW * 1e-3, X.f_roi, A)
    tau = X.tau[case.name] if case.name in X.tau else X.tau[case.substrate]
    C = G * tau
    dT_inf = P_abs / G
    dT_end = dT_inf * -np.expm1(-case.t_p / tau)
    return {
        "A_stack": A, "P_abs_W": P_abs, "E_abs_J": P_abs * case.t_p,
        "E_inc_J": case.P_mW * 1e-3 * case.t_p, "G_W_per_K": G, "C_J_per_K": C, "tau_s": tau,
        "dT_ss_K": dT_inf, "dT_end_K": dT_end, "fraction_of_ss": dT_end / dT_inf,
        "cooling_rate_K_per_s": dT_end / tau,          # |dT/dt| immediately after turn-off
        "t_cool_to_10pct_s": tau * math.log(10.0),
        "thermal_dose_K_s": dT_inf * (case.t_p),        # = integral of DT dt over all time (exact)
    }


def central_inputs(D=None, L=None, geo=None, tau_choice="central") -> Inputs:
    D = D or prm.dataset_parameters()
    geo = geo or geometry_from_dataset(D)
    kap = kappa_limits(geo, L)
    taus = {s: tau_reference(s, geo, L)[tau_choice] for s in ("graphene", "MoSe2")}
    return Inputs(
        A_sub={"graphene": D["A_graphene"].central, "MoSe2": D["A_MoSe2"].central},
        A_MoSe2_cal=D["A_MoSe2"].central, A_prec=D["A_precursor"].central, A_grid=D["A_grid"].central,
        R_cw=prm.CW_BENCHMARK.central, g_transfer=prm.ASSUMPTIONS["g_transfer"].central,
        kappa=kap["kappa_central"], tau=taus, f_roi=roi_fractions(geo)["footprint"], web_frac=geo.web_frac)


def tau_reference(substrate, geo, L=None) -> dict:
    """tau prior bounds: fast = shortest film-limited, slow = longest window-limited,
    central = log-midpoint (a statistical choice, NOT a measured value)."""
    t = tau_limits(substrate, geo, L)
    fast, slow = t["tau_film"][1], t["tau_window"][2]
    return {"fast": fast, "slow": slow, "central": math.sqrt(fast * slow)}


def tau_eq(t_p, fraction):
    """Single-exponential tau that reaches ``fraction`` of steady state at t = t_p."""
    return -t_p / math.log(1.0 - fraction)


def monte_carlo(n=20000, seed=2026, R_cw_range=(None, None), D=None, L=None, geo=None,
                tau_bounds=None, kappa_mode="membrane", cases=None) -> dict:
    """Propagate input uncertainty. Returns per-case arrays of derived quantities + inputs.

    Priors (all independent; same draw shared by all cases so case ratios are meaningful):
      A_MoSe2 ~ U(5, 7) %   (dataset range; the same draw is used in the CW calibration)
      A_gr    = 2.3 %        (dataset gives a single estimate)
      A_prec  ~ U(4, 6) %    (5 % dataset estimate +/- 1 %-point assumption)
      R_cw    ~ U(EELS-fit range)
      g_tr    ~ U(0.8, 1.2)  (assumption)
      kappa   ~ logU over the membrane-limited range (or 'all' = membrane low .. hole high)
      tau     ~ logU(fast, slow) with ONE quantile u shared by all cases.
                ``tau_bounds`` maps case name (or substrate) -> (fast, slow); default is
                the full physical bracket tau_film_min .. tau_window_max per substrate.
    """
    D = D or prm.dataset_parameters()
    geo = geo or geometry_from_dataset(D)
    rng = np.random.default_rng(seed)
    U = lambda lo, hi: rng.uniform(lo, hi, n)
    logU = lambda lo, hi: np.exp(rng.uniform(math.log(lo), math.log(hi), n))
    R_lo, R_hi = R_cw_range
    R_lo = R_lo or prm.CW_BENCHMARK.central
    R_hi = R_hi or prm.CW_BENCHMARK.central
    kap = kappa_limits(geo, L)
    A_mo = U(D["A_MoSe2"].low, D["A_MoSe2"].high)
    u_tau = rng.uniform(0.0, 1.0, n)
    if tau_bounds is None:
        tau_bounds = {s: (tau_reference(s, geo, L)["fast"], tau_reference(s, geo, L)["slow"])
                      for s in ("graphene", "MoSe2")}
    taus = {key: np.exp(math.log(lo) + u_tau * (math.log(hi) - math.log(lo)))
            for key, (lo, hi) in tau_bounds.items()}
    k_lo, k_hi = ((kap["kappa_low"], kap["kappa_high"]) if kappa_mode == "membrane"
                  else (kap["kappa_all_low"], kap["kappa_all_high"]))
    X = Inputs(
        A_sub={"graphene": np.full(n, D["A_graphene"].central), "MoSe2": A_mo}, A_MoSe2_cal=A_mo,
        A_prec=U(D["A_precursor"].low, D["A_precursor"].high), A_grid=D["A_grid"].central,
        R_cw=U(R_lo, R_hi), g_transfer=U(prm.ASSUMPTIONS["g_transfer"].low, prm.ASSUMPTIONS["g_transfer"].high),
        kappa=logU(k_lo, k_hi), tau=taus,
        f_roi=roi_fractions(geo)["footprint"], web_frac=geo.web_frac)
    out = {"inputs": X, "cases": {}}
    for c in (cases or required_cases(D)):
        out["cases"][c.name] = evaluate(c, X)
    return out


def ensemble_curves(case: Case, X: Inputs, t, n_max=3000):
    """DT(t) for (up to) n_max realisations of vectorised Inputs -> array (n, len(t))."""
    r = evaluate(case, X)
    n = min(len(np.atleast_1d(r["G_W_per_K"])), n_max)
    P_abs = np.broadcast_to(r["P_abs_W"], (len(np.atleast_1d(r["G_W_per_K"])),))[:n]
    G = np.atleast_1d(r["G_W_per_K"])[:n]
    C = np.atleast_1d(r["C_J_per_K"])[:n]
    return np.array([analytic_rise(t, P_abs[i], case.t_p, C[i], G[i]) for i in range(n)])
