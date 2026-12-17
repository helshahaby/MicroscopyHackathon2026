"""Physics-based cross-section model of a nanotube image profile, and its fit.

A tube lying flat is a cylindrical annulus (outer radius r_o, inner r_i) of wall material. Its projected
thickness across the axis at offset u is the chord length

    t(u) = 2 sqrt(r_o^2 - u^2) - 2 sqrt(max(r_i^2 - u^2, 0))   (|u| < r_o),  else 0,

which peaks at |u| = r_i (walls seen edge-on: the familiar dark wall fringes). In a weak-phase image near focus the
intensity is a blurred copy of t plus a defocus (Fresnel) term proportional to its second derivative:

    I(u) = b0 + b1 u + A (t * G_s)(u) + B (t * G_s)''(u).

(b0, b1, A, B) enter linearly and are solved by batched normal equations for every trial (c, r_o, r_i, s) of a
grid (variable projection); the best grid point is then refined locally. Units are the profile's sample units.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d


def chord(u: np.ndarray, r_o, r_i) -> np.ndarray:
    uo = np.sqrt(np.maximum(np.square(r_o) - u ** 2, 0.0))
    ui = np.sqrt(np.maximum(np.square(r_i) - u ** 2, 0.0))
    return 2.0 * (uo - ui)


@dataclass
class ProfileFit:
    c: float  # centre offset (u units)
    r_o: float
    r_i: float
    s: float  # blur (u units)
    beta: np.ndarray  # (b0, b1, A, B)
    rss: float
    r2: float
    chi2: float  # reduced chi^2 against the supplied noise
    snr: float  # peak-to-peak of the tube signal / noise
    ok: bool

    @property
    def A(self) -> float:
        return float(self.beta[2])

    @property
    def B(self) -> float:
        return float(self.beta[3])


def _designs(u: np.ndarray, c: np.ndarray, r_o: np.ndarray, r_i: np.ndarray, s_samples: float, du: float) -> np.ndarray:
    """Design matrices [K, U, 4] for K hypotheses sharing one blur."""
    t = chord(u[None, :] - c[:, None], r_o[:, None], r_i[:, None])
    g = gaussian_filter1d(t, s_samples, axis=1, mode="nearest") if s_samples >= 0.3 else t
    g2 = np.gradient(np.gradient(g, du, axis=1), du, axis=1)
    one = np.ones_like(g)
    return np.stack([one, np.broadcast_to(u, g.shape), g, g2], -1)


def _solve(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Batched least squares: (beta [K, 4], rss [K])."""
    XtX = np.einsum("kui,kuj->kij", X, X) + 1e-9 * np.eye(4)
    Xty = np.einsum("kui,u->ki", X, y)
    beta = np.linalg.solve(XtX, Xty[..., None])[..., 0]
    rss = float(y @ y) - np.einsum("ki,ki->k", beta, Xty)
    return beta, np.maximum(rss, 0.0)


def fit_profile(u: np.ndarray, y: np.ndarray, r0: float, noise: float, wall: float, s0: float = 1.0,
                c_max: float | None = None, refine: bool = True) -> ProfileFit:
    """Fit the annulus model to profile y(u). `r0`: outer-radius guess (sets the grid range); `wall`: one wall spacing
    (0.34 nm in u units); `noise`: per-sample noise sd of y (for chi^2 and SNR)."""
    good = np.isfinite(y)
    u, y = u[good], y[good]
    du = float(u[1] - u[0]) if len(u) > 1 else 1.0
    umax = float(np.abs(u).max())
    c_max = c_max if c_max is not None else max(r0, 3 * du)
    r_lo, r_hi = max(0.6 * wall, 0.35 * r0), min(0.9 * umax, 2.6 * r0)
    r_grid = np.geomspace(r_lo, max(r_hi, r_lo * 1.01), 28)
    f_grid = np.array([0.0, 0.35, 0.6, 0.8, 0.92])
    c_grid = np.linspace(-c_max, c_max, max(3, int(2 * c_max / max(du, 0.25 * r0)) | 1))
    s_grid = np.unique(np.clip(np.array([0.5, 1.0, 2.0]) * s0, 0.4 * du, None))
    def search(cg, rg, fg, sg, best):
        C, R, F = (a.ravel() for a in np.meshgrid(cg, rg, fg, indexing="ij"))
        ok = (np.abs(C) <= c_max) & (R <= 0.95 * umax) & (R >= 0.5 * wall)
        C, R, F = C[ok], R[ok], F[ok]
        RI = F * np.maximum(R - 0.5 * wall, 0.0)
        for s in sg:
            if s > 0.6 * R.max() + 3 * du or not len(C):
                continue
            _, rss = _solve(_designs(u, C, R, RI, s / du, du), y)
            k = int(np.argmin(rss))
            if rss[k] < best[0]:
                best = (float(rss[k]), (float(C[k]), float(R[k]), float(F[k]), float(s)))
        return best

    best = search(c_grid, r_grid, f_grid, s_grid, (np.inf, None))
    if best[1] is None:
        return ProfileFit(0.0, float("nan"), 0.0, 1.0, np.zeros(4), np.inf, 0.0, np.inf, 0.0, False)
    # local refinement: two rounds of batched grids around the best point (no sequential optimizer)
    dc, dlr, dfi, dls = (c_grid[1] - c_grid[0]) if len(c_grid) > 1 else du, np.log(r_grid[1] / r_grid[0]), 0.15, 0.35
    for _ in range(2 if refine else 0):
        c, r_o, fi, s = best[1]
        best = search(c + dc * np.linspace(-1, 1, 5), r_o * np.exp(dlr * np.linspace(-1, 1, 7)),
                      np.clip(fi + dfi * np.linspace(-1, 1, 5), 0.0, 0.97), s * np.exp(dls * np.array([-1.0, 0.0, 1.0])), best)
        dc, dlr, dfi, dls = dc / 2.5, dlr / 3, dfi / 2.5, dls / 2
    c, r_o, fi, s = best[1]
    r_i = fi * max(r_o - 0.5 * wall, 0.0)
    X = _designs(u, np.array([c]), np.array([r_o]), np.array([r_i]), s / du, du)
    beta, rss = _solve(X, y)
    beta, rss = beta[0], float(rss[0])
    tot = float(((y - y.mean()) ** 2).sum()) + 1e-30
    r2 = 1 - rss / tot
    chi2 = rss / len(y) / max(noise ** 2, 1e-30)
    tube = X[0, :, 2:] @ beta[2:]
    snr = float(np.ptp(tube)) / max(noise, 1e-12)
    ok = bool(np.isfinite(r_o) and r2 > 0.3 and snr > 3.0)
    return ProfileFit(c, r_o, r_i, s, beta, rss, r2, chi2, snr, ok)


def model_curve(u: np.ndarray, fit: ProfileFit) -> np.ndarray:
    du = float(u[1] - u[0])
    X = _designs(u, np.array([fit.c]), np.array([fit.r_o]), np.array([fit.r_i]), fit.s / du, du)
    return X[0] @ fit.beta
