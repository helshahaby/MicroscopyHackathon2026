"""Microscope sessions the agent drives: live (the simulator's own clock) or replay (cached real frames + the
measured cost model), behind one interface.

Why replay: an atomistic frame costs seconds of CPU; a fair benchmark runs several policies x seeds on the same
specimen. `ReplayMicroscope` therefore serves every frame from a per-(sample, seed) cache of REAL simulator frames,
acquiring any frame not yet cached through the live controller (at exactly the requested stage position and
imaging setting). Positions are snapped to a lattice so policies share frames. The replay clock charges
instrument time from the cost model measured on the live simulator (`experiments/calibrate_costs.py`): exposure
per frame (acquire takes exactly one exposure when settings are unchanged) + stage travel (0.05 s steps at
100 um/s) + a settings change. `LiveMicroscope` uses the simulator clock itself; tests/test_session.py checks that
both clocks agree.

Known approximation of replay: beam damage and contamination accumulate along the live path that first acquired
a frame, not along each policy's path. At our doses (< 1e3 e/A^2 per area, knock-on ~1e-5 per atom) this is
negligible; the live mode has none of this caveat.
"""
from __future__ import annotations

import hashlib
import os
import json
import logging
import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cnt_autopilot.data.samples import Sample
from cnt_autopilot.simulator.controller import Imaging, Observation, TEMController, travel_time

log = logging.getLogger(__name__)
CACHE_ROOT = Path(__file__).resolve().parents[3] / "outputs" / "frame_cache"
SNAP_M = 5e-9  # positions snapped to 5 nm so repeated visits hit the cache


@dataclass
class Event:
    kind: str  # "move" | "acquire" | "set"
    t0: float
    t1: float
    detail: dict = field(default_factory=dict)


class Microscope:
    """What a policy may do: move, acquire with an imaging setting, read the clock and dose bookkeeping."""

    def __init__(self):
        self.events: list[Event] = []
        self.dose_e_per_A2: dict[tuple[int, int], float] = {}

    @property
    def t(self) -> float:  # pragma: no cover - interface
        raise NotImplementedError

    @property
    def pos(self) -> tuple[float, float]:  # pragma: no cover
        raise NotImplementedError

    def goto(self, x: float, y: float) -> None:  # pragma: no cover
        raise NotImplementedError

    def acquire(self, im: Imaging) -> Observation:  # pragma: no cover
        raise NotImplementedError

    def _book_dose(self, obs: Observation) -> None:
        """Accumulated electron dose per ~1 um cell (e/A^2), from the console's dose rate x exposure."""
        key = (int(np.floor(obs.stage[0] / 1e-6)), int(np.floor(obs.stage[1] / 1e-6)))
        self.dose_e_per_A2[key] = self.dose_e_per_A2.get(key, 0.0) + obs.dose_rate * obs.exposure * 1e-20

    @property
    def max_dose(self) -> float:
        return max(self.dose_e_per_A2.values(), default=0.0)


def snap(v: float) -> float:
    return round(v / SNAP_M) * SNAP_M


class LiveMicroscope(Microscope):
    def __init__(self, ctl: TEMController):
        super().__init__()
        self.ctl = ctl
        self.t0 = ctl.t

    @property
    def t(self) -> float:
        return self.ctl.t - self.t0

    @property
    def pos(self) -> tuple[float, float]:
        return self.ctl.stage

    def goto(self, x: float, y: float) -> None:
        t0 = self.t
        self.ctl.move_to(snap(x), snap(y))
        self.events.append(Event("move", t0, self.t, {"x": x, "y": y}))

    def acquire(self, im: Imaging) -> Observation:
        t0 = self.t
        obs = self.ctl.acquire(im)
        self._book_dose(obs)
        self.events.append(Event("acquire", t0, self.t, {"imaging": im.name, "x": obs.stage[0], "y": obs.stage[1]}))
        return obs


class FrameCache:
    """Disk cache of real frames for one (sample, seed): key = (imaging, x, y) after snapping."""

    def __init__(self, sample: Sample, seed: int, root: Path = CACHE_ROOT):
        self.dir = root / f"{sample.split}-{sample.sid}-seed{seed}"
        self.dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(im: Imaging, x: float, y: float) -> str:
        raw = f"{im.name}|{im.mag:.0f}|{im.focus:.3e}|{im.exposure:.3f}|{round(x / SNAP_M)}|{round(y / SNAP_M)}"
        return hashlib.sha1(raw.encode()).hexdigest()[:16]

    def get(self, k: str) -> Observation | None:
        p = self.dir / f"{k}.npz"
        if not p.exists():
            return None
        try:
            z = np.load(p, allow_pickle=False)
            meta = json.loads(str(z["meta"]))
            return Observation(z["image"].astype(np.float32), meta["dx"], tuple(meta["stage"]), meta["t_end"], meta["exposure"],
                               meta["imaging"], meta["dose_here"], meta["dose_rate"], meta["controls"])
        except Exception:  # noqa: BLE001 - a corrupt cache entry is recomputed
            log.warning("bad cache entry %s, recomputing", p)
            return None

    def put(self, k: str, obs: Observation) -> None:
        meta = {"dx": obs.dx, "stage": list(obs.stage), "t_end": obs.t_end, "exposure": obs.exposure, "imaging": obs.imaging,
                "dose_here": obs.dose_here, "dose_rate": obs.dose_rate, "controls": obs.controls}
        tmp = self.dir / f"{k}.{os.getpid()}.tmp.npz"
        np.savez_compressed(tmp, image=obs.image.astype(np.float16), meta=json.dumps(meta))
        tmp.replace(self.dir / f"{k}.npz")

    def get_meas(self, k: str):
        p = self.dir / f"{k}.meas.pkl"
        if p.exists():
            try:
                with open(p, "rb") as fh:
                    return pickle.load(fh)
            except Exception:  # noqa: BLE001
                return None
        return None

    def put_meas(self, k: str, meas) -> None:
        tmp = self.dir / f"{k}.{os.getpid()}.tmp.pkl"
        with open(tmp, "wb") as fh:
            pickle.dump(meas, fh)
        tmp.replace(self.dir / f"{k}.meas.pkl")


class ReplayMicroscope(Microscope):
    """Cached real frames + the measured instrument-time cost model. Uncached frames are acquired live."""

    SET_COST = 0.001  # s: a settings change (measured: one 1 ms step)

    def __init__(self, sample: Sample, seed: int = 0, ctl: TEMController | None = None, cache: FrameCache | None = None):
        super().__init__()
        self.sample, self.seed = sample, seed
        self._ctl = ctl
        self.cache = cache or FrameCache(sample, seed)
        self._t = 0.0
        self._pos = (0.0, 0.0)
        self._im: Imaging | None = None
        self.n_live = 0
        self.n_cached = 0

    @property
    def ctl(self) -> TEMController:
        if self._ctl is None:
            self._ctl = TEMController(self.sample, seed=self.seed)
        return self._ctl

    @property
    def t(self) -> float:
        return self._t

    @property
    def pos(self) -> tuple[float, float]:
        return self._pos

    def goto(self, x: float, y: float) -> None:
        x, y = snap(x), snap(y)
        dt = travel_time(self._pos, (x, y))
        self.events.append(Event("move", self._t, self._t + dt, {"x": x, "y": y}))
        self._t += dt
        self._pos = (x, y)

    def acquire(self, im: Imaging) -> Observation:
        t0 = self._t
        if self._im != im:
            self._t += self.SET_COST
            self._im = im
        k = self.cache.key(im, *self._pos)
        obs = self.cache.get(k)
        if obs is None:
            c = self.ctl
            if abs(c.stage[0] - self._pos[0]) > 1e-12 or abs(c.stage[1] - self._pos[1]) > 1e-12:
                c.move_to(*self._pos)
            obs = c.acquire(im)
            self.cache.put(k, obs)
            self.n_live += 1
        else:
            self.n_cached += 1
        self._t += im.exposure
        self._book_dose(obs)
        self.events.append(Event("acquire", t0, self._t, {"imaging": im.name, "x": self._pos[0], "y": self._pos[1], "key": k}))
        obs.t_end = self._t
        obs.cache_key = k  # type: ignore[attr-defined]
        return obs
