"""Acquisition strategies compared in the benchmark. All act through the same real controls (stage x/y, a survey
or zoom imaging setting) and the same agent loop; they differ only in WHICH action they take next and WHEN they
stop.

* ReactorOnly    - no acquisition: the reactor-informed prior alone.
* RandomPolicy   - random lattice tiles anywhere in the region; zooms a random known candidate half of the time.
* FixedPolicy    - a typical manual protocol: square-spiral raster of survey tiles from the start; every tube found
                   is zoomed at the standard zoom magnification before moving on.
* GreedyPolicy   - greedy, distribution-agnostic: survey where the most tubes are expected per second (spatial
                   density model, pure exploitation); zoom the tube with the largest measurement uncertainty.
* BayesianPolicy - CNT Autopilot: every candidate action (survey tiles incl. exploration, zoom at 100 kx or 200 kx
                   on each candidate) is scored by its preposterior expected reduction of the W1 error of the
                   distribution estimate, per second of instrument time (exposure + stage travel); adaptive stop.
"""
from __future__ import annotations

import math

import numpy as np

from cnt_autopilot.active_learning.agent import Action, Agent
from cnt_autopilot.active_learning.value import Planner, blend_lambda, u_empirical
from cnt_autopilot.bayesian.spatial import lattice_neighbours, spiral
from cnt_autopilot.diameter.calibration import p_detect, rel_sd, survey_min_d
from cnt_autopilot.simulator.controller import travel_time


class Policy:
    name = "policy"
    last_best_rate: float | None = None

    def bind(self, agent: Agent) -> None:
        self.a = agent

    def choose(self) -> Action | None:  # pragma: no cover - interface
        raise NotImplementedError

    # helpers
    def survey_action(self, tile, reason: str, value=float("nan")) -> Action:
        x, y = self.a.tile_xy(tile)
        im = self.a.cfg.survey
        return Action("survey", x, y, im, reason, value, im.exposure + travel_time(self.a.scope.pos, (x, y)), tile=tile)

    def zoom_action(self, t, im, reason: str, value=float("nan")) -> Action:
        x, y = (float(v) for v in t.mid)
        return Action("zoom", x, y, im, reason, value, im.exposure + travel_time(self.a.scope.pos, (x, y)), target_uid=t.uid)


class ReactorOnly(Policy):
    name = "reactor_only"

    def choose(self):
        return Action("stop", reason="reactor-log prior only (no acquisition)")


class RandomPolicy(Policy):
    name = "random"

    def __init__(self, seed: int = 0, p_zoom: float = 0.5):
        self.rng = np.random.default_rng(seed)
        self.p_zoom = p_zoom

    def choose(self):
        cands = self.a.candidates()
        if cands and self.rng.random() < self.p_zoom:
            t = cands[self.rng.integers(len(cands))]
            return self.zoom_action(t, self.a.cfg.zoom, "random choice among known candidates")
        R = self.a.cfg.region_tiles
        for _ in range(100):
            tile = (int(self.rng.integers(-R, R + 1)), int(self.rng.integers(-R, R + 1)))
            if tile not in self.a.visited:
                return self.survey_action(tile, "random tile in the region")
        return None


class FixedPolicy(Policy):
    name = "fixed"

    def __init__(self):
        self.order = spiral((2 * 80 + 1) ** 2)
        self.k = 0

    def choose(self):
        cands = self.a.candidates()
        if cands:
            t = min(cands, key=lambda c: c.uid)
            return self.zoom_action(t, self.a.cfg.zoom, f"protocol: zoom every detection (tube #{t.uid})")
        while self.k < len(self.order):
            tile = self.order[self.k]
            self.k += 1
            if tile not in self.a.visited and self.a.in_region(tile):
                return self.survey_action(tile, f"protocol: next raster tile {tile}")
        return None


class GreedyPolicy(Policy):
    name = "greedy"

    def __init__(self, n_start: int = 3):
        self.n_start = n_start
        self.spiral = spiral(9)

    def _tile_options(self):
        a = self.a
        opts = set()
        for tile in a.visited:
            opts |= {n for n in lattice_neighbours(*tile, r=2) if n not in a.visited and a.in_region(n)}
        return list(opts)

    def choose(self):
        a = self.a
        cands = a.candidates()
        # greedy uncertainty reduction of individual measurements: the most uncertain tube first
        if cands:
            t = max(cands, key=lambda c: c.sd_nm)
            if t.sd_nm > 1.5 * rel_sd(t.d_nm, a.cfg.zoom.name) * t.d_nm:
                return self.zoom_action(t, a.cfg.zoom, f"greedy: largest measurement sd ({t.sd_nm:.2f} nm, tube #{t.uid})")
        if len(a.visited) < self.n_start:
            tile = next(s for s in self.spiral if s not in a.visited)
            return self.survey_action(tile, "greedy: initial tiles")
        opts = self._tile_options()
        if not opts:
            return None
        pts = np.array([a.tile_xy(o) for o in opts])
        lam = a.density.mean(pts)
        cost = np.array([a.cfg.survey.exposure + travel_time(a.scope.pos, tuple(p)) for p in pts])
        k = int(np.argmax(lam / cost))
        return self.survey_action(opts[k], f"greedy: most tubes per second expected here ({lam[k]:.2f} tubes / {cost[k]:.2f} s)")


class BayesianPolicy(Policy):
    """CNT Autopilot: expected W1-error reduction per second over all real actions."""

    name = "autopilot"

    def __init__(self, seed: int = 0, ucb_beta: float = 1.0, n_far: int = 6, k_mc: int = 8, explore_r: int = 2):
        self.rng = np.random.default_rng(seed)
        self.ucb_beta, self.n_far, self.k_mc, self.explore_r = ucb_beta, n_far, k_mc, explore_r
        self.spiral = spiral(9)
        self.last_best_rate = None

    def _tile_options(self):
        a = self.a
        opts = set()
        for tile in a.visited:
            opts |= {n for n in lattice_neighbours(*tile, r=self.explore_r) if n not in a.visited and a.in_region(n)}
        R = a.cfg.region_tiles
        # exploration: a few far tiles (clumped specimens: a dense region may be elsewhere)
        for _ in range(self.n_far):
            far = (int(self.rng.integers(-R, R + 1)), int(self.rng.integers(-R, R + 1)))
            if far not in a.visited:
                opts.add(far)
        if not a.visited:
            opts.add((0, 0))
        return list(opts)

    def _value_new_tube_total(self, planner: Planner, imaging: str) -> tuple[float, float]:
        """Value of one more tube measured at `imaging`: parametric (preposterior) + empirical part, weighted by
        the blend, and by its detection probability."""
        a = self.a
        v_par, d_mean = planner.value_new_tube(lambda d: rel_sd(d, imaging), k=self.k_mc, temper=a.cfg.prior.temper)
        d, sd, w = a.pop.arrays()
        n_eff = a.pop.n_eff()
        lam = blend_lambda(n_eff, a.cfg.prior.alpha)
        lam1 = blend_lambda(n_eff + 1, a.cfg.prior.alpha)
        if len(d) >= 2:
            ue = u_empirical(d, w, sd)
            ue1 = ue * math.sqrt(n_eff / (n_eff + 1))
            v_emp = lam * ue - lam1 * ue1 + (lam1 - lam) * 0.0
        else:
            v_emp = 0.0
        pd = p_detect(d_mean, imaging)
        return pd * ((1 - lam) * v_par + max(v_emp, 0.0)), d_mean

    def choose(self):
        a = self.a
        if len(a.visited) < 1:
            return self.survey_action((0, 0), "start: survey the first tile")
        planner = Planner(a.post, self.rng)
        options: list[Action] = []
        # --- survey tiles
        v_tube, d_mean = self._value_new_tube_total(planner, a.cfg.survey.name)
        tiles = self._tile_options()
        pts = np.array([a.tile_xy(t) for t in tiles])
        lam = a.density.ucb(pts, self.ucb_beta)
        for t, p, l in zip(tiles, pts, lam):
            act = self.survey_action(t, "", value=float(l * v_tube))
            act.reason = (f"survey: ~{l:.2f} tubes expected here (density model, UCB) x {v_tube:.4f} nm W1 gain per tube "
                          f"(typical predicted d {d_mean:.1f} nm)")
            options.append(act)
        # --- zoom candidates at 100 kx or 200 kx
        lam_b = blend_lambda(a.pop.n_eff(), a.cfg.prior.alpha)
        for c in a.candidates()[:25]:
            s_c = max(c.sd_nm / max(c.d_nm, 0.3), 0.02)
            d_c = c.d_nm
            if not c.evidence:  # a thin survey detection: only known to be below the evidence threshold
                d_c, s_c = min(c.d_nm, survey_min_d()) * 0.6, 0.6
            for im in (a.cfg.zoom, a.cfg.zoom_hi):
                v_par = planner.value_refine(d_c, s_c, lambda d, n=im.name: rel_sd(d, n), k=6, temper=a.cfg.prior.temper)
                # empirical part: replacing a coarse by a fine measurement removes that tube's excess noise
                s_f = rel_sd(c.d_nm, im.name)
                n_eff = max(a.pop.n_eff(), 1.0)
                v_emp = lam_b * 0.3 * max(c.sd_nm - s_f * c.d_nm, 0.0) / n_eff
                act = self.zoom_action(c, im, "", value=float((1 - lam_b) * v_par + v_emp))
                act.reason = (f"zoom {im.mag / 1e3:.0f} kx on tube #{c.uid} (survey d={c.d_nm:.1f}+-{c.sd_nm:.1f} nm -> "
                              f"+-{s_f * c.d_nm:.2f} nm): expected W1 gain {act.value:.4f} nm")
                options.append(act)
        rates = np.array([o.value / max(o.cost_s, 1e-3) for o in options])
        k = int(np.argmax(rates))
        self.last_best_rate = float(rates[k])
        best = options[k]
        best.reason += f" | {best.value / best.cost_s:.2e} nm/s (cost {best.cost_s:.2f} s)"
        return best


POLICIES = {"reactor_only": ReactorOnly, "random": RandomPolicy, "fixed": FixedPolicy, "greedy": GreedyPolicy, "autopilot": BayesianPolicy}
