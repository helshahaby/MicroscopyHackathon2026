"""Run one acquisition strategy on one sample (replay microscope with the shared real-frame cache).

python experiments/run_agent.py train S3 autopilot --budget 60 --seed 0
"""
import argparse, json, logging, pickle, time
import numpy as np
from pathlib import Path
from cnt_autopilot.active_learning.agent import Agent, AgentConfig
from cnt_autopilot.active_learning.policies import POLICIES
from cnt_autopilot.bayesian.prior import load_library
from cnt_autopilot.data.samples import get_sample
from cnt_autopilot.simulator.session import ReplayMicroscope
from cnt_autopilot.stopping.rules import StopConfig

ap = argparse.ArgumentParser()
ap.add_argument("split"); ap.add_argument("sid"); ap.add_argument("policy")
ap.add_argument("--budget", type=float, default=60); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--fixed-budget", action="store_true")
a = ap.parse_args()
logging.basicConfig(level=logging.WARNING)
s = get_sample(a.split, a.sid)
lib = [t for t in load_library(Path("models/prior_library.json")) if not (a.split == "train" and t.name == a.sid)]
vm = pickle.load(open("models/chunk_model_cv.pkl", "rb"))[a.sid] if a.split == "train" else "default"
scope = ReplayMicroscope(s, seed=0)
from cnt_autopilot.config import agent_config  # the same frozen/draft config as the benchmark and dashboard
cfg = agent_config(budget_s=a.budget, adaptive=(a.policy == "autopilot" and not a.fixed_budget))
agent = Agent(s.reactor, lib, scope, cfg, measure_cache=scope.cache, vision_model=vm)
pol = POLICIES[a.policy](seed=a.seed) if a.policy in ("random", "autopilot") else POLICIES[a.policy]()
w = time.time()
def show(ag, r): print(f"[{r.step:3d}] t={r.t:6.1f}s {r.kind:6s} ({r.x_um:6.2f},{r.y_um:6.2f}) {r.imaging:7s} +{r.new_tubes} tubes (n={r.n_tubes}, neff={r.n_eff:.1f}) U={r.u_total:.3f} q50={r.q50:.2f} | {r.reason[:110]}", flush=True)
pred = agent.run(pol, on_step=show)
print("STOP:", agent.stop_reason, "| wall", round(time.time() - w), "s | live frames", scope.n_live, "cached", scope.n_cached)
print(json.dumps(agent.summary(), indent=None, default=str))
if a.split in ("train", "eval"):
    from cnt_autopilot.evaluation.truth import truth_quantiles, w1
    print(f"W1 = {w1(pred, truth_quantiles(a.split)[a.sid]):.3f} nm (prior only: {w1(np.interp((np.arange(4000)+.5)/4000, (np.arange(1000)+.5)/1000, agent.post.__class__(s.reactor, lib, cfg.prior).parametric_quantiles()), truth_quantiles(a.split)[a.sid]):.3f})")
if a.split in ("train", "eval"):
    from cnt_autopilot.bayesian.prior import Q
    tq = truth_quantiles(a.split)[a.sid]
    d, sd, wt = agent.pop.arrays()
    eq = agent.pop.weighted_quantiles(Q)
    print("W1 parametric", round(float(np.abs(agent.post.parametric_quantiles() - tq).mean()), 3), "| empirical", round(float(np.abs(eq - tq).mean()), 3) if eq is not None else None,
          "| unweighted empirical", round(float(np.abs(np.quantile(d, Q) - tq).mean()), 3) if len(d) else None)
    print("measured d:", np.round(np.sort(d), 2).tolist()); print("weights:", np.round(wt[np.argsort(d)], 2).tolist())
    print("truth q05..q95:", np.round(tq[[50, 250, 500, 750, 950]], 2).tolist(), "| top templates", agent.post.top_templates(3))
