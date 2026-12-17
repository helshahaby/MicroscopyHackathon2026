"""Post-hoc tuning of the estimator blend (alpha) and the adaptive-stopping thresholds on TRAINING traces only.

Objective for stopping: J = mean W1 at the stop + KAPPA * mean instrument time at the stop
(KAPPA = 0.002 nm/s: one nanometre of W1 is worth 500 s of microscope time). Writes config/autopilot.toml.
"""
import itertools, json, pickle, sys
from pathlib import Path
import numpy as np
from cnt_autopilot.evaluation.benchmark import adaptive_stop_index, estimate_from
from cnt_autopilot.evaluation.truth import truth_quantiles
from cnt_autopilot.stopping.rules import StopConfig

KAPPA = 0.002
root = Path("outputs/benchmark/train")
tq = truth_quantiles("train")
runs = {}
for d in sorted(root.iterdir()):
    f = d / "autopilot_s0.trace.pkl"
    if f.exists():
        runs[d.name] = pickle.load(open(f, "rb"))
print("training traces:", sorted(runs))

def curve(tr, sid, alpha):
    return np.array([np.abs(estimate_from(r["pq"].astype(float), r.get("de", r["d"]), r.get("we", r["w"]), alpha) - tq[sid]).mean() for r in tr])

alphas = [5, 10, 20, 40, 80, 160, 1e9]
res_a = {}
for al in alphas:
    per = [curve(tr, sid, al) for sid, tr in runs.items()]
    res_a[al] = (np.mean([c[-1] for c in per]), np.mean([c.mean() for c in per]))
    print(f"alpha={al:g}: W1 at budget {res_a[al][0]:.3f}, W1 averaged over the trajectory {res_a[al][1]:.3f}")
alpha = min(alphas, key=lambda a: res_a[a][0] + res_a[a][1])
print("chosen alpha", alpha)
curves = {sid: curve(tr, sid, alpha) for sid, tr in runs.items()}
best = None
grid = itertools.product([0.05, 0.1, 0.15, 0.25], [1e-4, 3e-4, 1e-3, 3e-3, 1e-2], [3, 5, 8], [5, 10, 20])
rows = []
for u, rate, pat, mt in grid:
    cfg = StopConfig(budget_s=1e9, adaptive=True, u_target=u, min_value_rate=rate, patience=pat, min_tubes=mt)
    ws, ts = [], []
    for sid, tr in runs.items():
        k, _ = adaptive_stop_index(tr, cfg)
        ws.append(curves[sid][k]); ts.append(tr[k]["t"])
    J = np.mean(ws) + KAPPA * np.mean(ts)
    rows.append((J, np.mean(ws), np.mean(ts), u, rate, pat, mt))
rows.sort()
print("top stopping configs (J, W1, t, u_target, min_rate, patience, min_tubes):")
for r in rows[:8]: print("  " + "  ".join(f"{x:.4g}" for x in r))
full = (np.mean([c[-1] for c in curves.values()]), np.mean([tr[-1]["t"] for tr in runs.values()]))
print(f"run-to-budget reference: W1 {full[0]:.3f} at {full[1]:.1f} s; J={full[0] + KAPPA * full[1]:.3f}")
_, w, t, u, rate, pat, mt = rows[0]
cfg_txt = f"""# CNT Autopilot frozen configuration. Selected on TRAINING samples only (leave-one-out prior library, vision
# models that never saw the sample): experiments/prior_loo.py and experiments/tune_on_train.py. Do not tune on eval.

[prior]
beta = 1.0          # log-diameter shift per log-catalyst ratio (prior LOO)
tau = 0.10          # sd of the residual log-scale shift
alpha = {alpha:g}       # Dirichlet-process blend: pseudo-count of the parametric posterior (tuned on training traces)

[stop]
budget_s = 90.0     # hard instrument-time budget per sample (s)
max_frames = 400
max_dose_e_per_A2 = 50000.0
u_target = {u:g}     # nm: expected-W1 target
min_value_rate = {rate:g}   # nm/s: stop when no action buys more expected W1 reduction per second
patience = {pat}
min_tubes = {mt}
stability_tol = 0.03
# selection: J = W1 + {KAPPA} nm/s * t on training traces -> W1 {w:.3f} nm at {t:.1f} s (run-to-budget: {full[0]:.3f} nm at {full[1]:.1f} s)

[imaging.survey]
mag = 20000.0
focus = -4e-6
exposure = 0.5

[imaging.zoom]
mag = 100000.0
focus = -3e-7
exposure = 1.0

[imaging.zoom_hi]
mag = 200000.0
focus = -1.5e-7
exposure = 1.0

[benchmark]
split = "eval"
budget_s = 90.0
policies = ["autopilot", "fixed", "greedy", "random"]
seeds = [0, 1]          # policy seeds (random, autopilot); the specimen grid seed is 0
specimen_seed = 0
"""
if "--write" in sys.argv:
    Path("config/autopilot.toml").write_text(cfg_txt); print("wrote config/autopilot.toml")
json.dump({"alpha": {str(k): v for k, v in res_a.items()}, "stop_top": rows[:20], "kappa": KAPPA, "samples": sorted(runs)},
          open("outputs/tuning_train.json", "w"), indent=1, default=float)
