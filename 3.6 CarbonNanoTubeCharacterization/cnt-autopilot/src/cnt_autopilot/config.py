"""Configuration: config/autopilot.toml holds every frozen choice (prior, blend, stopping, imaging, benchmark
budget/seeds). Values were selected on TRAINING samples only (experiments/prior_loo.py, experiments/tune_on_train.py)
and then frozen before the evaluation benchmark."""
from __future__ import annotations

import tomllib
from dataclasses import fields, replace
from pathlib import Path

from cnt_autopilot.active_learning.agent import AgentConfig
from cnt_autopilot.bayesian.prior import PriorConfig
from cnt_autopilot.simulator.controller import Imaging
from cnt_autopilot.stopping.rules import StopConfig

ROOT = Path(__file__).resolve().parents[2]
DEFAULT = ROOT / "config" / "autopilot.toml"


def _apply(obj, d: dict):
    names = {f.name for f in fields(obj)}
    unknown = set(d) - names
    if unknown:
        raise KeyError(f"unknown keys for {type(obj).__name__}: {sorted(unknown)}")
    return replace(obj, **d)


def load(path: Path | str | None = None) -> dict:
    p = Path(path) if path else DEFAULT
    return tomllib.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def agent_config(path: Path | str | None = None, **stop_overrides) -> AgentConfig:
    c = load(path)
    prior = _apply(PriorConfig(), c.get("prior", {}))
    stop = _apply(StopConfig(), {**c.get("stop", {}), **stop_overrides})
    kw = {}
    for name in ("survey", "zoom", "zoom_hi"):
        if name in c.get("imaging", {}):
            v = c["imaging"][name]
            kw[name] = Imaging(v.get("name", name), float(v["mag"]), float(v["focus"]), float(v["exposure"]))
    agent = c.get("agent", {})
    return AgentConfig(prior=prior, stop=stop, **kw, **{k: v for k, v in agent.items() if k in {f.name for f in fields(AgentConfig)}})
