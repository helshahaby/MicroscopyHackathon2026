"""Gaussian beam profile, power fraction in an elliptical ROI, and absorbed power.

Elliptical TEM00 beam with 1/e^2 radii (wx, wy):

    I(x, y) = 2 P / (pi wx wy) * exp(-2 x^2/wx^2 - 2 y^2/wy^2)

which reduces to I(r) = 2P/(pi w^2) exp(-2 r^2/w^2) for wx = wy = w and integrates
to P over the plane.
"""
from __future__ import annotations

import math

import numpy as np


def gaussian_intensity(x, y, P, wx, wy):
    """Intensity [P-units / length^2] of an elliptical Gaussian beam centred at the origin."""
    return 2.0 * P / (math.pi * wx * wy) * np.exp(-2.0 * x ** 2 / wx ** 2 - 2.0 * y ** 2 / wy ** 2)


def power_fraction_ellipse(a, b, wx, wy, x0=0.0, y0=0.0, n_rho=400, n_theta=720):
    """Fraction of beam power inside the ellipse ((x-x0)/a)^2 + ((y-y0)/b)^2 <= 1.

    Axes of the ROI are aligned with the beam axes. Integrated numerically on a polar
    grid in normalised ellipse coordinates (x = x0 + a rho cos t, y = y0 + b rho sin t,
    Jacobian a b rho) with Gauss–Legendre nodes in rho and the periodic trapezoid rule
    in theta (spectrally accurate for a smooth periodic integrand).
    """
    rho, wr = np.polynomial.legendre.leggauss(n_rho)
    rho = 0.5 * (rho + 1.0)
    wr = 0.5 * wr
    th = np.linspace(0.0, 2.0 * math.pi, n_theta, endpoint=False)
    R, T = np.meshgrid(rho, th, indexing="ij")
    x = x0 + a * R * np.cos(T)
    y = y0 + b * R * np.sin(T)
    integrand = gaussian_intensity(x, y, 1.0, wx, wy) * a * b * R
    return float(np.sum(integrand * wr[:, None]) * (2.0 * math.pi / n_theta))


def power_fraction_beam_ellipse(scale=1.0):
    """Analytic fraction inside the beam-aligned ellipse with semi-axes (scale*wx, scale*wy)."""
    return 1.0 - math.exp(-2.0 * scale ** 2)


def sequential_absorptance(*layer_absorptances: float) -> float:
    """Total absorptance of a stack under the sequential (independent-layer) approximation.

    A_tot = 1 - prod(1 - A_i). Interference, reflection and angle/polarisation effects
    are neglected (explicitly stated initial approximation). The result is independent of
    layer order, so it does not matter whether the laser meets the precursor or the
    substrate first.
    """
    keep = 1.0
    for a in layer_absorptances:
        if np.any(np.asarray(a) < 0.0) or np.any(np.asarray(a) > 1.0):
            raise ValueError(f"absorptance {a} outside [0, 1]")
        keep = keep * (1.0 - a)
    return 1.0 - keep


def stack_absorptance(A_substrate, A_precursor, A_grid=0.0, grid_area_fraction=0.0):
    """Area-averaged absorptance of precursor/substrate film, optionally over a SiNx web.

    Over a hole the stack is precursor + substrate; over the web the SiNx layer is added.
    ``grid_area_fraction`` is the fraction of the ROI covered by SiNx (0 for a single hole).
    """
    over_hole = sequential_absorptance(A_precursor, A_substrate)
    over_web = sequential_absorptance(A_precursor, A_substrate, A_grid)
    return (1.0 - grid_area_fraction) * over_hole + grid_area_fraction * over_web


def absorbed_power(P_incident, roi_fraction, absorptance):
    """Absorbed power = incident power x beam fraction in ROI x stack absorptance."""
    return P_incident * roi_fraction * absorptance
