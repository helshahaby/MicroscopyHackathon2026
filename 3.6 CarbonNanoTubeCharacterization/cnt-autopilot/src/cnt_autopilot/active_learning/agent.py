"""The CNT Autopilot agent loop, shared by every acquisition strategy.

Each step: the policy proposes an action (survey a lattice tile, zoom on a candidate tube at a chosen
magnification, or stop) with its reason and expected value; the agent drives the microscope (real `temtwin`
controls through a Live or Replay microscope), measures the frame (CNT Vision), merges tubes into the population
(deduplicated in stage coordinates), updates the Bayesian posterior, records the decision, and applies the
stopping rule. Only the reactor log, frames and console readouts are used; no ground truth.
"""
from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from cnt_autopilot.active_learning.value import blend_lambda, u_empirical
from cnt_autopilot.bayesian.prior import Q, DiameterPosterior, PriorConfig, Template
from cnt_autopilot.bayesian.spatial import TileDensity
from cnt_autopilot.data.samples import Reactor
from cnt_autopilot.diameter.calibration import is_survey, p_detect
from cnt_autopilot.diameter.population import Population, TubeRecord
from cnt_autopilot.simulator.controller import SURVEY, ZOOM, ZOOM_HI, Imaging, Observation
from cnt_autopilot.simulator.session import Microscope
from cnt_autopilot.stopping.rules import StopConfig, StopState, check
from cnt_autopilot.vision.measure import TubeMeasurement, measure_frame

log = logging.getLogger(__name__)


@dataclass
class Action:
    kind: str  # "survey" | "zoom" | "stop"
    x: float = 0.0
    y: float = 0.0
    imaging: Imaging | None = None
    reason: str = ""
    value: float = float("nan")  # expected W1 reduction (nm), when the policy computes one
    cost_s: float = float("nan")
    tile: tuple[int, int] | None = None
    target_uid: int | None = None


@dataclass
class DecisionRecord:
    step: int
    t: float
    kind: str
    x_um: float
    y_um: float
    imaging: str
    reason: str
    value: float
    cost_s: float
    new_tubes: int
    reobserved: int
    n_tubes: int
    n_eff: float
    u_total: float
    q10: float
    q50: float
    q90: float
    top_template: str
    wall_s: float


@dataclass
class AgentConfig:
    survey: Imaging = SURVEY
    zoom: Imaging = ZOOM
    zoom_hi: Imaging = ZOOM_HI
    tile_m: float | None = None  # survey lattice pitch; None: 98% of the survey field of view (n = 512 px)
    region_um: float = 40.0  # tiles within +-region_um of the start
    prior: PriorConfig = field(default_factory=PriorConfig)
    stop: StopConfig = field(default_factory=StopConfig)
    density_ell_m: float = 4e-6
    use_ipw: bool = True

    def __post_init__(self):
        if self.tile_m is None:
            self.tile_m = 0.98 * self.survey.dx * 512

    @property
    def region_tiles(self) -> int:
        return int(self.region_um * 1e-6 / self.tile_m)


class Agent:
    def __init__(self, reactor: Reactor, library: list[Template], scope: Microscope, cfg: AgentConfig | None = None,
                 measure_cache=None, vision_model="default"):
        self.cfg = cfg or AgentConfig()
        self.reactor = reactor
        self.scope = scope
        self.post = DiameterPosterior(reactor, library, self.cfg.prior)
        self.pop = Population(detection=p_detect if self.cfg.use_ipw else None)
        self.density = TileDensity(ell_m=self.cfg.density_ell_m)
        self.visited: set[tuple[int, int]] = set()
        self.zoomed: set[int] = set()
        self.decisions: list[DecisionRecord] = []
        self.frames: list[tuple[Observation, list[TubeMeasurement], Action]] = []
        self.stop_state = StopState()
        self.stop_reason = ""
        self.measure_cache = measure_cache
        self._last_est: np.ndarray | None = None
        self._est_changes: list[float] = []
        self.keep_frames = False
        self.vision_model = vision_model
        self.record_trace = False
        self.trace: list[dict] = []  # per step: what post-hoc tuning of the blend/stopping needs (no truth)

    # ------------------------------------------------------------------ geometry
    def tile_xy(self, tile: tuple[int, int]) -> tuple[float, float]:
        return tile[0] * self.cfg.tile_m, tile[1] * self.cfg.tile_m

    def in_region(self, tile: tuple[int, int]) -> bool:
        return max(abs(tile[0]), abs(tile[1])) <= self.cfg.region_tiles

    def candidates(self) -> list[TubeRecord]:
        """Tubes known only from a survey frame (not yet measured at a zoom magnification)."""
        return [t for t in self.pop.tubes if is_survey(t.imaging) and t.uid not in self.zoomed]

    # ------------------------------------------------------------------ estimate
    def _sync_posterior(self) -> None:
        d, sd, w = self.pop.arrays()
        wc = self.pop.censored()
        tot = w.sum() + wc.sum()
        k = (len(w) + len(wc)) / tot if tot > 0 else 1.0  # IPW/confidence re-weighting without inflating the evidence count
        if len(d) or len(wc):
            self.post.update(d, w * k, s_meas=np.maximum(sd / np.maximum(d, 0.3), 0.02), censored_w=wc * k, censor_nm=self.pop.censored_limits())
        else:
            self.post.update(np.zeros(0))

    def _imputed(self) -> tuple[np.ndarray, np.ndarray]:
        """Pseudo-observations for censored tubes: 5 conditional quantiles of the parametric estimate below the
        censoring diameter, each carrying a fifth of the tube's weight."""
        wc = self.pop.censored()
        if not len(wc):
            return np.zeros(0), np.zeros(0)
        pq = self.post.parametric_quantiles()
        pts_all, w_all = [], []
        for w_i, D in zip(wc, self.pop.censored_limits()):
            F = float(np.interp(D, pq, Q, left=0.0, right=1.0))
            if F <= 1e-3:
                continue
            pts_all.append(np.interp(np.array([0.1, 0.3, 0.5, 0.7, 0.9]) * F, Q, pq))
            w_all.append(np.full(5, w_i / 5.0))
        if not pts_all:
            return np.zeros(0), np.zeros(0)
        return np.concatenate(pts_all), np.concatenate(w_all)

    def empirical(self) -> tuple[np.ndarray, np.ndarray]:
        """Measured diameters and weights, plus imputed pseudo-observations for censored detections."""
        d, sd, w = self.pop.arrays()
        if self.cfg.prior.contam > 0 and len(d):  # artifacts (contamination model) lose their weight
            w = w * self.post.inlier_prob(d, np.maximum(sd / np.maximum(d, 0.3), 0.02))
        di, wi = self._imputed()
        return np.r_[d, di], np.r_[w, wi]

    def estimate(self) -> np.ndarray:
        """Final quantile function at the 1000 score quantiles: blend of posterior median quantiles and the
        weighted empirical quantiles (Dirichlet-process style, concentration alpha)."""
        pq = self.post.parametric_quantiles()
        d, w = self.empirical()
        if len(d) == 0:
            return pq
        o = np.argsort(d)
        cw = np.cumsum(w[o])
        cw = (cw - 0.5 * w[o]) / cw[-1]
        eq = np.interp(Q, cw, d[o])
        n_eff = w.sum() ** 2 / max((w ** 2).sum(), 1e-12)
        lam = blend_lambda(n_eff, self.cfg.prior.alpha)
        return np.sort((1 - lam) * pq + lam * eq)

    def u_total(self) -> float:
        up = self.post.expected_w1_uncertainty()
        d, w = self.empirical()
        if len(d) < 2:
            return up
        _, sd, _ = self.pop.arrays()
        sd_all = np.r_[sd, np.full(len(d) - len(sd), 0.5)]  # imputed points: only known to lie below the threshold
        n_eff = w.sum() ** 2 / max((w ** 2).sum(), 1e-12)
        lam = blend_lambda(n_eff, self.cfg.prior.alpha)
        return (1 - lam) * up + lam * u_empirical(d, w, sd_all)

    def predictions(self, n: int = 4000) -> np.ndarray:
        """An array of diameters (nm) whose quantiles reproduce the estimate (for predictions.npz)."""
        qs = self.estimate()
        grid = (np.arange(n) + 0.5) / n
        return np.interp(grid, Q, qs)

    # ------------------------------------------------------------------ acting
    def _measure(self, obs: Observation) -> list[TubeMeasurement]:
        key = getattr(obs, "cache_key", None)
        if key is not None and self.measure_cache is not None:
            m = self.measure_cache.get_meas(key)
            if m is not None:
                return m
        m = measure_frame(obs.image, obs.dx, model=self.vision_model)
        if key is not None and self.measure_cache is not None:
            self.measure_cache.put_meas(key, m)
            hook = getattr(self.scope, "on_measured", None)
            if hook is not None:
                hook(key)
        return m

    def execute(self, a: Action) -> tuple[int, int]:
        self.scope.goto(a.x, a.y)
        obs = self.scope.acquire(a.imaging)
        meas = self._measure(obs)
        new, seen = self.pop.add_frame(obs, meas)
        if a.kind == "survey":
            self.visited.add(a.tile)
            self.density.add(a.x, a.y, sum(1 for m in meas if m.confidence >= 0.05))
        elif a.target_uid is not None:
            self.zoomed.add(a.target_uid)
            # anything else re-observed at zoom also counts as zoomed
            for t in self.pop.tubes:
                if not is_survey(t.imaging):
                    self.zoomed.add(t.uid)
        if self.keep_frames:
            self.frames.append((obs, meas, a))
        self._sync_posterior()
        return new, seen

    def start(self, policy) -> None:
        self._sync_posterior()
        policy.bind(self)
        self._policy = policy
        self.pending: Action | None = None
        self.done = False

    def next_action(self) -> Action | None:
        """The action the policy will take next (computed once; `step` then executes exactly this action)."""
        if getattr(self, "pending", None) is None and not self.done:
            self.pending = self._policy.choose()
        return self.pending

    def step(self, on_step=None) -> DecisionRecord | None:
        """Execute one decision: act, measure, update, log, apply the stopping rule. None when finished."""
        if self.done:
            return None
        policy = self._policy
        w0 = time.perf_counter()
        a = self.next_action()
        self.pending = None
        if a is None or a.kind == "stop":
            self.stop_reason = a.reason if a else "policy has no action left"
            self.done = True
            return None
        new, seen = self.execute(a)
        est = self.estimate()
        change = float(np.abs(est - self._last_est).mean()) if self._last_est is not None else None
        self._last_est = est
        if change is not None:
            self._est_changes.append(change)
        u = self.u_total()
        tops = self.post.top_templates(1)
        d_, _, _ = self.pop.arrays()
        rec = DecisionRecord(len(self.decisions), self.scope.t, a.kind, a.x * 1e6, a.y * 1e6, a.imaging.name if a.imaging else "", a.reason,
                             a.value, a.cost_s, new, seen, len(d_), self.pop.n_eff(), u, float(np.interp(0.1, Q, est)),
                             float(np.interp(0.5, Q, est)), float(np.interp(0.9, Q, est)), f"{tops[0][0]} (w={tops[0][2]:.2f})",
                             time.perf_counter() - w0)
        self.decisions.append(rec)
        if self.record_trace:
            d_t, sd_t, w_t = self.pop.arrays()
            de, we = self.empirical()
            self.trace.append({"t": self.scope.t, "kind": a.kind, "d": d_t.copy(), "sd": sd_t.copy(), "w": w_t.copy(), "de": de, "we": we,
                               "n_censored": len(self.pop.censored()), "wc": self.pop.censored().copy(), "wc_lim": self.pop.censored_limits(),
                               "pq": self.post.parametric_quantiles().astype(np.float32), "u_param": self.post.expected_w1_uncertainty(),
                               "u_total": u, "best_rate": getattr(policy, "last_best_rate", None), "change": change,
                               "dose": self.scope.max_dose})
        if on_step:
            on_step(self, rec)
        recent = max(self._est_changes[-self.cfg.stop.patience:]) if len(self._est_changes) >= self.cfg.stop.patience else None
        stop, why = check(self.cfg.stop, self.stop_state, self.scope.t, len(self.decisions), self.scope.max_dose, len(d_), u,
                          getattr(policy, "last_best_rate", None), recent)
        if stop:
            self.stop_reason = why
            self.done = True
        return rec

    def run(self, policy, max_steps: int = 10_000, on_step=None) -> np.ndarray:
        self.start(policy)
        for _ in range(max_steps):
            if self.step(on_step) is None or self.done:
                break
        return self.predictions()

    def summary(self) -> dict:
        d, sd, w = self.pop.arrays()
        kinds = {}
        for r in self.decisions:
            kinds[r.kind] = kinds.get(r.kind, 0) + 1
        return {"t_s": self.scope.t, "frames": len(self.decisions), "by_kind": kinds, "n_tubes": int(len(d)), "n_eff": self.pop.n_eff(),
                "mean_conf": float(np.mean([t.confidence for t in self.pop.tubes])) if self.pop.tubes else 0.0,
                "max_dose_e_per_A2": self.scope.max_dose, "stop_reason": self.stop_reason, "u_total": self.u_total(),
                "time_move_s": sum(e.t1 - e.t0 for e in self.scope.events if e.kind == "move"),
                "time_acquire_s": sum(e.t1 - e.t0 for e in self.scope.events if e.kind == "acquire")}

    def decisions_table(self) -> list[dict]:
        return [asdict(r) for r in self.decisions]

