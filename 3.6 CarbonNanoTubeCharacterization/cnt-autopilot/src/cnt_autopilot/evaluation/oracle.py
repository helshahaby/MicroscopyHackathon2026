"""Ground-truth oracle on a live simulation. OFFLINE ONLY (calibration datasets, diagnostics, scoring).

Wraps `temtwin.Truth`: the true view position (`obs.view_x/y`, which differs from the stage readout by the
goniometer's play and drift) and the nanotube segments in a rectangle (`Truth.tubes`).
"""
from __future__ import annotations

import numpy as np

from cnt_autopilot.data.samples import Sample
from cnt_autopilot.simulator.controller import Observation, TEMController


def open_with_oracle(sample: Sample, seed: int = 0, n: int = 512) -> tuple[TEMController, "Oracle"]:
    ctl = TEMController(sample, seed=seed, n=n, keep_truth_for_oracle=True)
    return ctl, Oracle(ctl._take_truth())


class Oracle:
    def __init__(self, truth):
        self._truth = truth

    def view_centre(self) -> np.ndarray:
        o = self._truth.obs()
        return np.array([o["obs.view_x"], o["obs.view_y"]])

    def tubes(self, x0: float, y0: float, x1: float, y1: float) -> list[dict]:
        return list(self._truth.tubes(x0, y0, x1, y1))

    def strands(self, x0: float, y0: float, x1: float, y1: float) -> dict[int, dict]:
        """Whole tubes (strands) meeting a rectangle: outer diameter (nm), walls, bundle, length, segment points."""
        out: dict[int, dict] = {}
        for t in self.tubes(x0, y0, x1, y1):
            s = out.setdefault(t["strand"], {"outer_nm": t["outer"] * 1e9, "walls": len(t["walls"]), "bundle": t["bundle"], "length": t["length"], "pts": []})
            s["pts"] += [t["a"][:2], t["b"][:2]]
        return out

    def in_view(self, obs: Observation, view_centre: np.ndarray | None = None) -> list[dict]:
        """Tube segments in the frame, with end points in that frame's pixel coordinates (row, col), using the TRUE
        view centre (captured right after the acquisition)."""
        c = self.view_centre() if view_centre is None else view_centre
        n = obs.image.shape[0]
        h = obs.dx * n / 2
        out = []
        for t in self.tubes(c[0] - h, c[1] - h, c[0] + h, c[1] + h):
            pa = ((t["a"][1] - c[1]) / obs.dx + n / 2 - 0.5, (t["a"][0] - c[0]) / obs.dx + n / 2 - 0.5)
            pb = ((t["b"][1] - c[1]) / obs.dx + n / 2 - 0.5, (t["b"][0] - c[0]) / obs.dx + n / 2 - 0.5)
            out.append({**t, "pa": pa, "pb": pb, "outer_nm": t["outer"] * 1e9})
        return out
