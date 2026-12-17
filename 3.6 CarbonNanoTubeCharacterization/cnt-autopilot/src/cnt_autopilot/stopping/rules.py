"""Adaptive stopping: stop when the estimate is good enough, when another acquisition is not worth its time, or
when a hard budget (time, dose, frames) is reached. No ground truth is used; thresholds are validated offline on
training samples (experiments/tune_stopping.py) and frozen in config/autopilot.toml.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class StopConfig:
    budget_s: float = 120.0  # hard instrument-time budget
    max_frames: int = 400
    max_dose_e_per_A2: float = 5e4  # per ~1 um cell: far below CNT knock-on damage at 200 kV (~1e6)
    adaptive: bool = True  # False: run to budget (baselines)
    u_target: float = 0.12  # nm: expected W1 error at which the estimate is considered done
    min_value_rate: float = 2e-4  # nm of expected W1 reduction per second of instrument time
    patience: int = 4  # consecutive low-value decisions before stopping
    min_tubes: int = 8  # never stop adaptively before this many unique tubes (unless budget)
    stability_tol: float = 0.03  # nm: max change of the estimate over the last `patience` updates


@dataclass
class StopState:
    low_value_streak: int = 0
    history_u: list = None  # type: ignore[assignment]

    def __post_init__(self):
        self.history_u = []


def check(cfg: StopConfig, st: StopState, t: float, frames: int, max_dose: float, n_tubes: int, u_total: float,
          best_rate: float | None, est_change: float | None) -> tuple[bool, str]:
    if t >= cfg.budget_s:
        return True, f"time budget reached ({t:.1f} s >= {cfg.budget_s:.0f} s)"
    if frames >= cfg.max_frames:
        return True, f"frame budget reached ({frames})"
    if max_dose >= cfg.max_dose_e_per_A2:
        return True, f"dose budget reached ({max_dose:.3g} e/A^2)"
    if not cfg.adaptive:
        return False, ""
    st.history_u.append(u_total)
    if best_rate is not None and best_rate < cfg.min_value_rate:
        st.low_value_streak += 1
    else:
        st.low_value_streak = 0
    if n_tubes < cfg.min_tubes:
        return False, ""
    stable = est_change is not None and est_change < cfg.stability_tol
    if u_total <= cfg.u_target and stable:
        return True, f"estimate converged: expected W1 error {u_total:.3f} nm <= {cfg.u_target} nm and stable (change {est_change:.3f} nm)"
    if st.low_value_streak >= cfg.patience:
        return True, (f"acquisition no longer worth its time: best expected gain {best_rate:.2e} nm/s < {cfg.min_value_rate:.0e} "
                      f"for {st.low_value_streak} decisions")
    return False, ""
