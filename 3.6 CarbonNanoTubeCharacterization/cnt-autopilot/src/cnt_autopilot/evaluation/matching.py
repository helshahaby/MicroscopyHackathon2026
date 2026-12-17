"""Match measured tubes to true tube segments in the same frame (offline validation only)."""
from __future__ import annotations

import numpy as np


def match(meas_p0: np.ndarray, meas_p1: np.ndarray, truth: list[dict], dx_nm: float, tol_nm: float = 1.5) -> dict | None:
    """The true segment best explaining a measured axis (row, col px): parallel (|cos| > 0.9), overlapping along its
    length, perpendicular offset < its outer radius + tol. Returns that truth dict plus 'offset_nm'."""
    t = meas_p1 - meas_p0
    L = max(np.hypot(*t), 1e-9)
    t = t / L
    mid = 0.5 * (meas_p0 + meas_p1)
    best, bd = None, np.inf
    for tr in truth:
        a, b = np.array(tr["pa"]), np.array(tr["pb"])
        v = b - a
        lv = np.hypot(*v)
        if lv < 1e-9:
            continue
        v = v / lv
        if abs(t @ v) < 0.9:
            continue
        w = mid - a
        s = w @ v
        if s < -L / 2 or s > lv + L / 2:
            continue
        perp = abs(w[0] * v[1] - w[1] * v[0]) * dx_nm
        if perp < tr["outer_nm"] / 2 + tol_nm and perp < bd:
            best, bd = tr, perp
    if best is None:
        return None
    return {**best, "offset_nm": bd}
