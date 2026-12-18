"""TEM controller around the official `temtwin` Python API (tem_sim/py).

Only documented operator calls are used: `temtwin.open`, `Instrument.set/get/console/acquire/move_to/wait`, and the
`Frame` it returns (`data` e-/px float32, `dx` m/px from the console's `obs.dx`, `t`, `exposure`, `controls`,
`console`). The `Truth` half of `temtwin.open` is dropped here: the agent's microscope has no ground truth. The
evaluation-side oracle (`cnt_autopilot.evaluation.oracle`) opens its own handle to the same simulation.

Windows note: tem_sim auto-selects a wgpu GPU path for multislice; on our Windows/NVIDIA machine that path
crashes with an access violation at atomistic magnifications, so `TEM_GPU=0` (the simulator's documented CPU
fallback) is set before import unless the user overrides it.
"""
from __future__ import annotations

import logging
import math
import os
import time
from dataclasses import dataclass, field

import numpy as np

if os.environ.get("CNT_ALLOW_GPU") != "1":  # explicit opt-in only: the GPU path crashes on our Windows machine
    os.environ["TEM_GPU"] = "0"
import temtwin  # noqa: E402

from cnt_autopilot.data.samples import Sample  # noqa: E402

log = logging.getLogger(__name__)

DET_PX = 20e-6  # m, detector pixel of the default instrument: dx = DET_PX / mag (checked live against obs.dx)
STAGE_SPEED = 100e-6  # m/s goniometer speed (default instrument); used only for travel-time *estimates*


@dataclass(frozen=True)
class Imaging:
    """One imaging setting the agent may choose (all are real `temtwin.CONTROLS`)."""

    name: str
    mag: float
    focus: float  # obj.focus, m (negative = underfocus)
    exposure: float  # s

    @property
    def dx(self) -> float:
        return DET_PX / self.mag


SURVEY = Imaging("survey", 20_000, -4e-6, 0.5)
ZOOM = Imaging("zoom", 100_000, -3e-7, 1.0)
ZOOM_HI = Imaging("zoom_hi", 200_000, -1.5e-7, 1.0)


@dataclass
class Observation:
    """What the agent receives from one acquisition."""

    image: np.ndarray  # e-/px, float32 [n, n]
    dx: float  # m/px (console obs.dx)
    stage: tuple[float, float]  # console stage readout (m) = commanded stage position
    t_end: float  # instrument time at readout (s)
    exposure: float
    imaging: str
    dose_here: float  # console obs.dose_here (e-/m^2 accumulated where the beam is)
    dose_rate: float  # console obs.dose_rate (e-/m^2/s)
    controls: dict = field(default_factory=dict)

    def pixel_to_stage(self, row: np.ndarray, col: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Pixel centre -> specimen-plane position (m), using the console stage readout and pixel size."""
        n = self.image.shape[0]
        return (self.stage[0] + (np.asarray(col) + 0.5 - n / 2) * self.dx, self.stage[1] + (np.asarray(row) + 0.5 - n / 2) * self.dx)

    def stage_to_pixel(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = self.image.shape[0]
        return ((np.asarray(y) - self.stage[1]) / self.dx + n / 2 - 0.5, (np.asarray(x) - self.stage[0]) / self.dx + n / 2 - 0.5)


@dataclass
class ActionRecord:
    kind: str  # "init" | "move" | "set" | "acquire" | "calibrate"
    t_start: float
    t_end: float
    detail: dict

    @property
    def dt(self) -> float:
        return self.t_end - self.t_start


class TEMController:
    """The agent's microscope: one specimen loaded, operator controls only."""

    def __init__(self, sample: Sample, seed: int = 0, n: int = 512, keep_truth_for_oracle: bool = False):
        self.sample = sample
        self.seed = seed
        self.n = n
        t0 = time.perf_counter()
        scope, truth = temtwin.open(sample.scene_name, samples=[sample.specimen._for_simulator()], seed=seed, n=n)
        self._scope = scope
        # The truth handle is never stored on the agent's controller; the oracle gets it via `_take_truth` once.
        self.__truth = truth if keep_truth_for_oracle else None
        del truth
        self.history: list[ActionRecord] = []
        self._c2_cache: dict[float, float] = {}
        self._current: Imaging | None = None
        self.wall_s = time.perf_counter() - t0
        self._log("init", self.t, self.t, {"scene": sample.scene_name, "seed": seed, "n": n})

    # ------------------------------------------------------------------ plumbing
    def _take_truth(self):
        """Hand the truth handle to the oracle (evaluation side) exactly once."""
        t, self.__truth = self.__truth, None
        if t is None:
            raise RuntimeError("no truth handle: controller opened without keep_truth_for_oracle")
        return t

    @property
    def t(self) -> float:
        return float(self._scope.t)

    def console(self) -> dict:
        return dict(self._scope.console())

    def _log(self, kind: str, t0: float, t1: float, detail: dict) -> None:
        self.history.append(ActionRecord(kind, t0, t1, detail))

    @property
    def stage(self) -> tuple[float, float]:
        c = self.console()
        return float(c["obs.stage_x"]), float(c["obs.stage_y"])

    # ------------------------------------------------------------------ controls
    def move_to(self, x: float, y: float) -> float:
        """Drive the stage (instrument time passes at the goniometer's speed); returns the time it took."""
        t0 = self.t
        self._scope.move_to(float(x), float(y), dt=0.05)
        self._log("move", t0, self.t, {"x": x, "y": y})
        return self.t - t0

    def _c2_for_radius(self, r_need: float) -> float:
        """Calibrate INTENSITY (c2) from the console's beam-radius readout: the most converged beam whose radius
        still covers `r_need` (overfocus side). Cached per radius bucket; costs a few ms of instrument time."""
        key = round(r_need * 1e9, -1)
        if key in self._c2_cache:
            return self._c2_cache[key]
        t0 = self.t
        best = 20.0
        for c2 in np.arange(21.25, 24.01, 0.05):
            self._scope.set("c2", float(c2))
            self._scope.wait(1e-3, dt=1e-3)
            if self.console()["obs.radius"] >= r_need:
                best = float(c2)
                break
        self._c2_cache[key] = best
        self._log("calibrate", t0, self.t, {"c2": best, "r_need": r_need})
        return best

    def set_imaging(self, im: Imaging) -> None:
        if self._current == im:
            return
        t0 = self.t
        half_diag = im.dx * self.n / 2 * math.sqrt(2)
        c2 = self._c2_for_radius(1.15 * half_diag)
        self._scope.set({"mag": im.mag, "obj.focus": im.focus, "c2": c2, "exposure": im.exposure})
        self._current = im
        self._log("set", t0, self.t, {"imaging": im.name, "mag": im.mag, "focus": im.focus, "c2": c2})

    def acquire(self, im: Imaging | None = None) -> Observation:
        if im is not None:
            self.set_imaging(im)
        if self._current is None:
            raise RuntimeError("set_imaging first")
        t0, w0 = self.t, time.perf_counter()
        f = self._scope.acquire()
        self.wall_s += time.perf_counter() - w0
        c = f.console
        dx = float(f.dx)
        if abs(dx - self._current.dx) > 1e-3 * self._current.dx:
            log.warning("console pixel size %.4g differs from DET_PX/mag %.4g", dx, self._current.dx)
        obs = Observation(np.asarray(f.data, np.float32), dx, (float(c["obs.stage_x"]), float(c["obs.stage_y"])), float(f.t), float(f.exposure),
                          self._current.name, float(c.get("obs.dose_here", 0.0)), float(c.get("obs.dose_rate", 0.0)),
                          {k: f.controls[k] for k in ("mag", "obj.focus", "c2", "exposure", "ht")})
        self._log("acquire", t0, self.t, {"imaging": self._current.name, "stage": obs.stage})
        return obs

    # ------------------------------------------------------------------ bookkeeping
    def time_by_kind(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for a in self.history:
            out[a.kind] = out.get(a.kind, 0.0) + a.dt
        return out


def travel_time(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Instrument time of a stage move a -> b as measured on the simulator (`experiments/calibrate_costs.py`):
    the goniometer drives x and y together at STAGE_SPEED; `move_to` polls in 0.05 s steps."""
    d = math.hypot(b[0] - a[0], b[1] - a[1])
    if d == 0:
        return 0.0
    return 0.05 * math.ceil((d / STAGE_SPEED) / 0.05 + 1)
