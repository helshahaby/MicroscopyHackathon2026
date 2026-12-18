"""Benchmark harness (offline: may use ground truth for scoring, never inside a run).

One run = one (split, sample, policy, seed) driven to a fixed instrument-time budget on the replay microscope with
the shared real-frame cache, recording a per-step trace. From the trace:
  * learning curves: official W1 of the estimate after every acquisition, vs count and vs instrument time;
  * the adaptive-stop result: the frozen stopping rule (`stopping.rules.check`) replayed step by step on exactly
    the quantities the live agent sees (it never influences which action is taken, so truncation is exact).
"""
from __future__ import annotations

import json
import logging
import os
import pickle
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import numpy as np

from cnt_autopilot.active_learning.agent import Agent, AgentConfig
from cnt_autopilot.active_learning.policies import POLICIES
from cnt_autopilot.active_learning.value import blend_lambda
from cnt_autopilot.bayesian.prior import Q, DiameterPosterior, PriorConfig, load_library
from cnt_autopilot.data.samples import get_sample
from cnt_autopilot.simulator.session import ReplayMicroscope
from cnt_autopilot.stopping.rules import StopConfig, StopState, check

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[3]
STOP_FILE = ROOT / "outputs" / "STOP"  # create this file to stop runs gracefully (checkpoint first)
CHECKPOINT_EVERY = 10


class StopRequested(Exception):
    pass


def _checkpoint(out_dir: Path, tag: str, agent, note: str) -> None:
    """Partial run state: decisions + trace so far (frames themselves are already in the frame cache, so a
    resumed run replays them at no simulation cost)."""
    tmp = out_dir / f"{tag}.partial.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        pickle.dump({"note": note, "t": agent.scope.t, "decisions": agent.decisions_table(), "trace": agent.trace,
                     "summary": agent.summary()}, fh)
    tmp.replace(out_dir / f"{tag}.partial.pkl")


def estimate_from(pq: np.ndarray, d: np.ndarray, w: np.ndarray, alpha: float) -> np.ndarray:
    """The agent's final estimator, recomputed from a trace step (same formula as Agent.estimate)."""
    if len(d) == 0:
        return pq
    o = np.argsort(d)
    cw = np.cumsum(w[o])
    cw = (cw - 0.5 * w[o]) / cw[-1]
    eq = np.interp(Q, cw, d[o])
    n_eff = w.sum() ** 2 / max((w ** 2).sum(), 1e-12)
    lam = blend_lambda(n_eff, alpha)
    return np.sort((1 - lam) * pq + lam * eq)


def adaptive_stop_index(trace: list[dict], cfg: StopConfig) -> tuple[int, str]:
    """Replay the runtime stopping rule over a trace; returns (last executed step index, reason)."""
    st = StopState()
    changes: list[float] = []
    for i, r in enumerate(trace):
        if r["change"] is not None:
            changes.append(r["change"])
        recent = max(changes[-cfg.patience:]) if len(changes) >= cfg.patience else None
        stop, why = check(cfg, st, r["t"], i + 1, r.get("dose", 0.0), len(r["d"]), r["u_total"], r["best_rate"], recent)
        if stop:
            return i, why
    return len(trace) - 1, "end of trace (budget)"


def library_for(split: str, sid: str) -> list:
    lib = load_library(ROOT / "models" / "prior_library.json")
    return [t for t in lib if not (split == "train" and t.name == sid)]  # leave-one-out on training samples


def vision_for(split: str, sid: str):
    if split == "train":  # the fold model that never saw this training synthesis
        with open(ROOT / "models" / "chunk_model_cv.pkl", "rb") as fh:
            return pickle.load(fh)[sid]
    return "default"


def run_one(split: str, sid: str, policy: str, seed: int, budget_s: float, out_dir: Path, prior: PriorConfig | None = None,
            stop: StopConfig | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{policy}_s{seed}"
    fj = out_dir / f"{tag}.json"
    if fj.exists():
        return json.loads(fj.read_text())
    s = get_sample(split, sid)
    lib = library_for(split, sid)
    scope = ReplayMicroscope(s, seed=0, lean=True, need_images=False)  # benchmark: measurements suffice (disk)
    from cnt_autopilot.config import agent_config  # frozen config/autopilot.toml (defaults if absent)

    cfg = agent_config(budget_s=budget_s, adaptive=False)
    if prior is not None:
        cfg.prior = prior
    agent = Agent(s.reactor, lib, scope, cfg, measure_cache=scope.cache, vision_model=vision_for(split, sid))
    agent.record_trace = True
    pol = POLICIES[policy](seed=seed) if policy in ("random", "autopilot") else POLICIES[policy]()
    w0 = time.perf_counter()

    def on_step(ag, rec):
        if STOP_FILE.exists():
            _checkpoint(out_dir, tag, ag, "stopped on request (outputs/STOP)")
            raise StopRequested(f"{tag}: stopped at step {rec.step} after checkpoint")
        if (rec.step + 1) % CHECKPOINT_EVERY == 0:
            _checkpoint(out_dir, tag, ag, "periodic")

    pred = agent.run(pol, on_step=on_step)
    res = {"split": split, "sid": sid, "policy": policy, "seed": seed, "budget_s": budget_s, "summary": agent.summary(),
           "wall_s": time.perf_counter() - w0, "live_frames": scope.n_live, "cached_frames": scope.n_cached,
           "prior_quantiles": DiameterPosterior(s.reactor, lib, cfg.prior).parametric_quantiles().tolist(),
           "decisions": agent.decisions_table(), "reactor": s.reactor.as_dict()}
    with open(out_dir / f"{tag}.trace.pkl", "wb") as fh:
        pickle.dump(agent.trace, fh)
    np.save(out_dir / f"{tag}.pred.npy", pred)
    fj.write_text(json.dumps(res, default=float))
    (out_dir / f"{tag}.partial.pkl").unlink(missing_ok=True)  # complete: the checkpoint is superseded
    return res


def score_run(res: dict, trace: list[dict], truth_q: np.ndarray, alpha: float, stop: StopConfig | None) -> dict:
    """Official W1 per step (learning curve), at the budget end, and at the adaptive stop."""
    w1s, ts, ns = [], [], []
    for r in trace:
        est = estimate_from(r["pq"].astype(float), r.get("de", r["d"]), r.get("we", r["w"]), alpha)
        w1s.append(float(np.abs(est - truth_q).mean()))
        ts.append(r["t"])
        ns.append(len(r["d"]))
    prior_w1 = float(np.abs(np.asarray(res["prior_quantiles"]) - truth_q).mean())
    out = {"prior_w1": prior_w1, "curve_t": ts, "curve_w1": w1s, "curve_n": ns, "final_w1": w1s[-1] if w1s else prior_w1,
           "final_t": ts[-1] if ts else 0.0, "frames": len(trace)}
    if stop is not None and trace:
        k, why = adaptive_stop_index(trace, stop)
        out.update({"stop_w1": w1s[k], "stop_t": ts[k], "stop_frames": k + 1, "stop_reason": why, "stop_n": ns[k]})
    return out


def worker(job: tuple) -> str:
    split, sid, policy, seed, budget, out_root = job
    try:
        run_one(split, sid, policy, seed, budget, Path(out_root) / split / sid)
        return f"ok {split}/{sid} {policy} s{seed}"
    except StopRequested as e:
        return f"STOPPED {e}"
    except Exception as e:  # noqa: BLE001 - keep the batch going; the error is reported
        return f"FAIL {split}/{sid} {policy} s{seed}: {e}\n{traceback.format_exc()}"
