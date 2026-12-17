"""Stretch goal: axisymmetric radial heat-conduction model (kept separate from the
validated lumped model).

Geometry (axisymmetric, beam centred on one grid hole):
    0 < r < R_hole      suspended film: precursor + substrate (sheet conductance K_f)
    R_hole < r < R_win  homogenised membrane: perforated SiNx (Maxwell–Garnett) + film
    r = R_win           Si frame held at T0 (Dirichlet); r = 0 symmetry.

Source: axisymmetric-equivalent Gaussian with w_eq = sqrt(wx wy) (same peak intensity and
total power as the elliptical beam), absorbed with the local absorptance.

    c(r) dT/dt = (1/r) d/dr ( r K(r) dT/dr ) + A(r) I(r)

Finite-volume discretisation on a graded radial grid. The semi-discrete linear system
M dT/dt = -L T + Q (M diagonal, L symmetric) is solved *exactly in time* by a symmetric
eigendecomposition, so there is no time-step error and any pulse width is resolved:

    T(t) = M^-1/2 V diag((1 - e^{-lambda t})/lambda) V^T M^-1/2 Q    (step response)
    pulse: T(t) = S(t) - S(t - t_p) H(t - t_p)

Properties are temperature independent (linear model), radiation is neglected by default. At the
hole scale it is negligible, but the warm membrane region is large: with emissivity 1 it would
carry ~40-60 % of the absorbed power, so ``emissivity`` > 0 enables a linearised sensitivity test.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import parameters as prm
from . import thermal_model as tm


@dataclass
class RadialSetup:
    substrate: str
    with_precursor: bool = True
    n_hole: int = 60
    n_out: int = 180
    L: dict | None = None        # literature values (floats); defaults to central values
    emissivity: float = 0.0      # optional linearised radiation (both faces); 0 = neglected (default)


def _lit(L):
    base = {k: p.central for k, p in prm.LITERATURE.items()}
    if L:
        base.update(L)
    return base


def build_system(setup: RadialSetup, geo: tm.Geometry, A_sub: float, A_prec: float, A_grid: float):
    """Return (r_edges, r_centres, M [J/K], Lmat [W/K], q_unit [W per W incident])."""
    L = _lit(setup.L)
    if not setup.with_precursor:
        L = {**L, "t_prec": 0.0}
    K_f, c_f = tm.film_props(setup.substrate, L)
    K_S = tm.sinx_sheet_conductance(L["k_SiNx"], geo)
    c_S = L["cv_SiNx"] * geo.t_SiNx * geo.web_frac
    A_hole = tm.lp.sequential_absorptance(A_prec if setup.with_precursor else 0.0, A_sub)
    A_web = tm.lp.stack_absorptance(A_sub, A_prec if setup.with_precursor else 0.0, A_grid, geo.web_frac)

    e1 = np.linspace(0.0, geo.R_hole, setup.n_hole + 1)
    e2 = geo.R_hole + (geo.R_window - geo.R_hole) * (np.geomspace(1.0, 1.0 + 4000.0, setup.n_out + 1) - 1.0) / 4000.0
    edges = np.concatenate([e1, e2[1:]])
    rc = 0.5 * (edges[1:] + edges[:-1])
    n = len(rc)
    inside = rc < geo.R_hole
    K = np.where(inside, K_f, K_S + K_f)
    c = np.where(inside, c_f, c_S + c_f)
    A = np.where(inside, A_hole, A_web)
    area = math.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    M = c * area
    w2 = geo.wx * geo.wy
    frac = np.exp(-2.0 * edges[:-1] ** 2 / w2) - np.exp(-2.0 * edges[1:] ** 2 / w2)  # beam power per ring
    q = A * frac
    # Face conductances: series resistance of the two half-cells (cylindrical log form).
    Lmat = np.zeros((n, n))
    for i in range(n - 1):
        rf = edges[i + 1]
        R1 = math.log(rf / rc[i]) / (2 * math.pi * K[i]) if rc[i] > 0 else 0.0
        R2 = math.log(rc[i + 1] / rf) / (2 * math.pi * K[i + 1])
        g = 1.0 / (R1 + R2)
        Lmat[i, i] += g
        Lmat[i + 1, i + 1] += g
        Lmat[i, i + 1] -= g
        Lmat[i + 1, i] -= g
    g_out = 2 * math.pi * K[-1] / math.log(edges[-1] / rc[-1])
    Lmat[-1, -1] += g_out
    if setup.emissivity > 0:
        # linearised radiation from both faces at T0 = 298 K: h = 2 * eps * 4 sigma T0^3
        h_rad = 2.0 * setup.emissivity * 4.0 * 5.670374419e-8 * 298.0 ** 3
        Lmat[np.diag_indices(n)] += h_rad * area
    return edges, rc, M, Lmat, q


class RadialModel:
    """Exact-in-time solution of the discretised radial problem for unit incident power."""

    def __init__(self, setup: RadialSetup, geo: tm.Geometry, A_sub, A_prec, A_grid):
        self.setup, self.geo = setup, geo
        self.edges, self.r, self.M, self.Lmat, self.q = build_system(setup, geo, A_sub, A_prec, A_grid)
        s = 1.0 / np.sqrt(self.M)
        S = (s[:, None] * self.Lmat) * s[None, :]
        self.lam, self.V = np.linalg.eigh(S)
        self.s = s
        self.b = self.V.T @ (s * self.q)                    # modal forcing (unit incident power)
        self.area = math.pi * (self.edges[1:] ** 2 - self.edges[:-1] ** 2)

    def steady(self, P_inc=1.0):
        return P_inc * np.linalg.solve(self.Lmat, self.q)

    def step(self, t, P_inc=1.0):
        """Step response DT(r, t) [K] for constant incident power switched on at t = 0."""
        t = np.atleast_1d(np.asarray(t, float))
        fac = -np.expm1(-np.outer(t, self.lam)) / self.lam      # (nt, nmodes)
        return P_inc * ((fac * self.b) @ self.V.T) * self.s     # (nt, nr)

    def pulse(self, t, t_p, P_inc=1.0):
        t = np.atleast_1d(np.asarray(t, float))
        out = self.step(np.clip(t, 0, None), P_inc)
        late = t > t_p
        if late.any():
            out[late] -= self.step(t[late] - t_p, P_inc)
        return out

    def hole_mean(self, T):
        """Area-weighted mean over the suspended hole (the imaged/EELS region)."""
        m = self.r < self.geo.R_hole
        return (T[..., m] * self.area[m]).sum(-1) / self.area[m].sum()

    def value_at(self, T, r):
        return np.array([np.interp(r, self.r, row) for row in np.atleast_2d(T)])


# ======================================================================================
# Calibrated study: refit the scale factor eta to the CW benchmark for every corner of
# the literature parameter box, then predict the three cases.
# ======================================================================================

CORNER_KEYS = ("k_SiNx", "cv_SiNx", "k_MoSe2", "k_graphene", "t_prec")


def _corner_dicts():
    import itertools

    L = prm.LITERATURE
    yield "central", {k: L[k].central for k in L}
    for combo in itertools.product(*[(L[k].low, L[k].high) for k in CORNER_KEYS]):
        d = {k: L[k].central for k in L}
        d.update(dict(zip(CORNER_KEYS, combo)))
        yield "corner", d


def radial_study(geo: tm.Geometry, D, cases, R_cw_K_per_mW: float, t_plot=None) -> dict:
    """Return per-corner results and central-case time curves.

    For each parameter set:
      eta = R_cw / (bottom-up CW hole-mean response of bare MoSe2 per mW)
    eta absorbs every scale error common to CW and pulsed runs (laser-to-specimen
    transmission, absorptance scale, heat-sinking scale). It is the ONLY fitted number.
    """
    A_mo = D["A_MoSe2"].central
    A_gr = D["A_graphene"].central
    A_p = D["A_precursor"].central
    A_g = D["A_grid"].central
    w_eq = math.sqrt(geo.wx * geo.wy)
    rows, central = [], None
    for tag, Ld in _corner_dicts():
        cw = RadialModel(RadialSetup("MoSe2", with_precursor=False, L=Ld), geo, A_mo, 0.0, A_g)
        cw_resp = float(cw.hole_mean(cw.steady(1e-3)))      # K per mW, bottom-up
        eta = R_cw_K_per_mW / cw_resp
        models = {"MoSe2": RadialModel(RadialSetup("MoSe2", L=Ld), geo, A_mo, A_p, A_g),
                  "graphene": RadialModel(RadialSetup("graphene", L=Ld), geo, A_gr, A_p, A_g)}
        row = {"tag": tag, **{k: Ld[k] for k in CORNER_KEYS}, "cw_bottom_up_K_per_mW": cw_resp, "eta": eta}
        for c in cases:
            m = models[c.substrate]
            P = c.P_mW * 1e-3
            ss = m.hole_mean(m.steady(P))
            T_end = m.step(np.array([c.t_p]), P)[0]
            row[f"{c.name}|F_end"] = float(m.hole_mean(T_end) / ss)
            row[f"{c.name}|dT_end_hole_mean_K"] = float(eta * m.hole_mean(T_end))
            row[f"{c.name}|dT_end_center_K"] = float(eta * T_end[0])
            row[f"{c.name}|dT_end_hole_edge_K"] = float(eta * np.interp(geo.R_hole, m.r, T_end))
            row[f"{c.name}|dT_end_beam_edge_K"] = float(eta * np.interp(w_eq, m.r, T_end))
            row[f"{c.name}|bottom_up_dT_end_hole_mean_K"] = float(m.hole_mean(T_end))
        rows.append(row)
        if tag == "central":
            central = {"models": models, "eta": eta, "L": Ld}
    curves = {}
    if t_plot is not None:
        for c in cases:
            m = central["models"][c.substrate]
            T = central["eta"] * m.pulse(t_plot(c), c.t_p, c.P_mW * 1e-3)
            curves[c.name] = {"t": t_plot(c), "center": T[:, 0], "hole_mean": m.hole_mean(T),
                              "hole_edge": np.array([np.interp(geo.R_hole, m.r, x) for x in T]),
                              "beam_edge": np.array([np.interp(w_eq, m.r, x) for x in T])}
        # radial profiles at end of pulse
        for c in cases:
            m = central["models"][c.substrate]
            curves[c.name]["r"] = m.r
            curves[c.name]["profile_end"] = central["eta"] * m.step(np.array([c.t_p]), c.P_mW * 1e-3)[0]
    import pandas as pd

    return {"table": pd.DataFrame(rows), "curves": curves, "eta_central": central["eta"]}
