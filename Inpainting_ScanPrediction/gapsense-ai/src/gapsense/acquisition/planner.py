"""Adaptive scan-line planning.

Separation of concerns (no ground-truth leakage):
  * ``ScanSimulator`` is the only object that holds the ground truth. It reveals the values of
    the scan lines it is asked to measure, and nothing else.
  * Planners receive a ``PlannerInput`` built from measured data and model outputs only:
    measured image (NaN elsewhere), measured rows, current reconstruction, current uncertainty,
    previous frames' reconstructions. There is no field through which ground truth could enter.

Scan lines are image rows (fast-scan axis horizontal, as in the SICM data).

Priority components (all configurable weights):
  variance     mean predictive variance along the line
  max_unc      maximum predictive std along the line
  structure    mean gradient magnitude of the current reconstruction along the line
  temporal     mean |R_{t-1} - R_{t-2}| along the line (only from past reconstructions)
  expected error reduction: line variance spread to neighbouring lines with a Gaussian kernel
  (measuring a line also constrains its neighbours), used with greedy neighbour suppression.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class PlannerInput:
    measured: np.ndarray            # (H,W) measured values, NaN where not measured
    measured_rows: frozenset        # indices of fully measured lines
    recon: np.ndarray               # current reconstruction (H,W)
    std: np.ndarray                 # current predictive std (H,W), 0 on measured pixels
    prev_recons: tuple = ()         # past reconstructions, most recent first


class ScanSimulator:
    """Holds the ground truth; reveals only requested lines. Counts every line it reveals."""

    def __init__(self, ground_truth: np.ndarray):
        self.__gt = np.asarray(ground_truth, np.float64)
        self.lines_revealed = 0

    @property
    def shape(self):
        return self.__gt.shape

    def measure(self, rows) -> dict:
        rows = sorted(set(int(r) for r in rows))
        self.lines_revealed += len(rows)
        return {r: self.__gt[r].copy() for r in rows}

    def evaluation_ground_truth(self):
        """For METRICS only (called by the evaluation code, never by planners)."""
        return self.__gt


def _norm(v):
    v = np.asarray(v, np.float64)
    s = v.max() - v.min()
    return (v - v.min()) / s if s > 0 else np.zeros_like(v)


def line_priority(inp: PlannerInput, w_var=1.0, w_max=0.0, w_struct=0.0, w_temp=0.0, kernel_sigma=1.5):
    """Per-line acquisition priority (higher = scan first). Components normalised to [0,1]."""
    var_line = (inp.std ** 2).mean(axis=1)
    comps = {"variance": _norm(var_line), "max_unc": _norm(inp.std.max(axis=1))}
    gy, gx = np.gradient(inp.recon)
    comps["structure"] = _norm(np.hypot(gy, gx).mean(axis=1))
    if len(inp.prev_recons) >= 1:
        comps["temporal"] = _norm(np.abs(inp.recon - inp.prev_recons[0]).mean(axis=1))
    else:
        comps["temporal"] = np.zeros(inp.recon.shape[0])
    p = w_var * comps["variance"] + w_max * comps["max_unc"] + w_temp * comps["temporal"]
    if w_struct:
        p = p * (1 + w_struct * comps["structure"])          # structure modulates uncertainty
    if kernel_sigma:
        # expected error reduction: measuring line r also informs neighbouring lines
        r = np.arange(-int(4 * kernel_sigma), int(4 * kernel_sigma) + 1)
        k = np.exp(-r ** 2 / (2 * kernel_sigma ** 2))
        p = np.convolve(p, k, mode="same")
    comps["priority"] = p
    return comps


def greedy_select(priority, measured_rows, k, suppress=2):
    """Pick k unmeasured lines by priority with neighbour suppression (diversity)."""
    p = np.asarray(priority, np.float64).copy()
    H = len(p)
    avail = np.ones(H, bool)
    avail[list(measured_rows)] = False
    chosen = []
    for _ in range(min(k, int(avail.sum()))):
        cand = np.where(avail)[0]
        r = int(cand[np.argmax(p[cand])])
        chosen.append(r)
        avail[r] = False
        lo, hi = max(0, r - suppress), min(H, r + suppress + 1)
        d = np.abs(np.arange(lo, hi) - r)
        p[lo:hi] *= np.where(d == 0, 0, d / (suppress + 1))
    return chosen


# ---------------------------------------------------------------- strategies
def plan_random(inp: PlannerInput, k, rng):
    cand = np.setdiff1d(np.arange(inp.recon.shape[0]), list(inp.measured_rows))
    return list(rng.choice(cand, min(k, len(cand)), replace=False))


def plan_regular(inp: PlannerInput, k, rng=None):
    """Fill the largest gaps first (midpoint of the largest unmeasured run) - the best
    non-adaptive way to densify a scan."""
    H = inp.recon.shape[0]
    meas = set(inp.measured_rows)
    chosen = []
    for _ in range(k):
        rows = sorted(meas)
        edges = [-1] + rows + [H]
        best, gap = None, 0
        for a, b in zip(edges, edges[1:]):
            if b - a - 1 > gap:
                gap, best = b - a - 1, (a, b)
        if best is None:
            break
        a, b = best
        r = (max(a, 0) + min(b, H - 1)) // 2 if a >= 0 and b < H else (0 if a < 0 else H - 1)
        if r in meas:
            r = a + 1 if a + 1 not in meas else b - 1
        meas.add(r)
        chosen.append(r)
    return chosen


def plan_uncertainty(inp: PlannerInput, k, rng=None):
    return greedy_select(line_priority(inp, 1, 0, 0, 0)["priority"], inp.measured_rows, k)


def plan_uncertainty_structure(inp: PlannerInput, k, rng=None, w_struct=2.0, w_max=0.5):
    return greedy_select(line_priority(inp, 1, w_max, w_struct, 0)["priority"], inp.measured_rows, k)


def plan_structure(inp: PlannerInput, k, rng=None):
    """Control: structure (gradient of the current reconstruction) only, no uncertainty."""
    return greedy_select(line_priority(inp, 0, 0, 0, 0)["structure"], inp.measured_rows, k)


def plan_temporal(inp: PlannerInput, k, rng=None, w_temp=1.0, w_struct=2.0):
    return greedy_select(line_priority(inp, 1, 0.5, w_struct, w_temp)["priority"], inp.measured_rows, k)


STRATEGIES = {"random": plan_random, "regular": plan_regular, "uncertainty": plan_uncertainty,
              "uncertainty_structure": plan_uncertainty_structure, "structure": plan_structure,
              "temporal": plan_temporal}


# ---------------------------------------------------------------- simulated closed loop
@dataclass
class LoopResult:
    strategy: str
    history: list = field(default_factory=list)     # per round: dict(lines, rows_added, recon, std)
    final_mask: np.ndarray | None = None


def initial_rows(H, fraction_measured, kind="regular", rng=None):
    n = max(2, int(round(H * fraction_measured)))
    if kind == "regular":
        return sorted(set(np.round(np.linspace(0, H - 1, n)).astype(int).tolist()))
    return sorted(rng.choice(H, n, replace=False).tolist())


def run_loop(sim: ScanSimulator, reconstruct, strategy, init_rows, budget_lines, rounds=4, rng=None,
             prev_recons=()):
    """Initial partial scan -> reconstruct -> select lines -> reveal -> reconstruct ... until the
    budget is spent. `reconstruct(measured, mask_missing) -> (mean, std)` sees measured data only."""
    rng = rng or np.random.default_rng(0)
    H, W = sim.shape
    measured = np.full((H, W), np.nan)
    for r, v in sim.measure(init_rows).items():
        measured[r] = v
    rows = set(init_rows)
    res = LoopResult(strategy)
    per_round = np.diff(np.round(np.linspace(0, budget_lines, rounds + 1)).astype(int))
    for k in list(per_round) + [None]:
        mask = np.isnan(measured)
        mean, std = reconstruct(np.nan_to_num(measured), mask)
        res.history.append(dict(lines=len(rows), recon=mean, std=std, mask=mask.copy()))
        if k is None:
            break
        inp = PlannerInput(measured.copy(), frozenset(rows), mean, std, tuple(prev_recons))
        new = STRATEGIES[strategy](inp, int(k), rng)
        assert not (set(new) & rows), "planner re-selected a measured line"
        for r, v in sim.measure(new).items():
            measured[r] = v
        rows |= set(int(x) for x in new)
        res.history[-1]["rows_added"] = sorted(int(x) for x in new)
    res.final_mask = np.isnan(measured)
    return res
