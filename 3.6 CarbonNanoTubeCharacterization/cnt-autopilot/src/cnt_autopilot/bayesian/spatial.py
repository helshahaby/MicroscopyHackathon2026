"""Where are the tubes? A kernel Gamma-Poisson model of tube counts per survey tile.

Tube fields in these specimens are clumped (log-density field with ~10 um correlation), so counts from visited
tiles inform nearby tiles. For a tile centred at x:

    lambda(x) | data ~ Gamma(a0 + sum_i K(x, x_i) n_i,  b0 + sum_i K(x, x_i)),   K Gaussian with length ell,

giving a posterior mean and an upper confidence bound used for exploration. a0/b0 is the prior mean count per
tile (set from the first tiles if unknown: an empirical-Bayes start of 0.5 tubes per tile is used).
"""
from __future__ import annotations

import math

import numpy as np


class TileDensity:
    def __init__(self, ell_m: float = 4e-6, a0: float = 0.5, b0: float = 1.0):
        self.ell = ell_m
        self.a0, self.b0 = a0, b0
        self.xy: list[tuple[float, float]] = []
        self.n: list[float] = []

    def add(self, x: float, y: float, count: float) -> None:
        self.xy.append((x, y))
        self.n.append(float(count))

    def _k(self, pts: np.ndarray) -> np.ndarray:
        if not self.xy:
            return np.zeros((len(pts), 0))
        P = np.asarray(self.xy)
        d2 = ((pts[:, None, :] - P[None, :, :]) ** 2).sum(-1)
        return np.exp(-0.5 * d2 / self.ell ** 2)

    def posterior(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(shape a, rate b) of the Gamma posterior of the mean count at each point."""
        pts = np.atleast_2d(pts)
        K = self._k(pts)
        n = np.asarray(self.n)
        # empirical-Bayes global mean once data exist
        m0 = (sum(self.n) + self.a0) / (len(self.n) + self.b0) if self.n else self.a0 / self.b0
        a = m0 * self.b0 + (K @ n if len(n) else 0.0)
        b = self.b0 + K.sum(1)
        return a, b

    def mean(self, pts: np.ndarray) -> np.ndarray:
        a, b = self.posterior(pts)
        return a / b

    def ucb(self, pts: np.ndarray, beta: float = 1.0) -> np.ndarray:
        a, b = self.posterior(pts)
        return a / b + beta * np.sqrt(a) / b

    def global_mean(self) -> float:
        return (sum(self.n) + self.a0) / (len(self.n) + self.b0)


def spiral(n: int) -> list[tuple[int, int]]:
    """Square spiral of lattice indices from (0, 0) outward (fixed raster protocol)."""
    out = [(0, 0)]
    x = y = 0
    dx, dy = 1, 0
    seg, steps, turns = 1, 0, 0
    while len(out) < n:
        x, y = x + dx, y + dy
        out.append((x, y))
        steps += 1
        if steps == seg:
            steps = 0
            dx, dy = -dy, dx
            turns += 1
            if turns % 2 == 0:
                seg += 1
    return out


def lattice_neighbours(i: int, j: int, r: int = 1) -> list[tuple[int, int]]:
    return [(i + a, j + b) for a in range(-r, r + 1) for b in range(-r, r + 1) if (a, b) != (0, 0)]


def dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])
