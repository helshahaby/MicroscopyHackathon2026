"""Leave-one-out tuning of the reactor prior on the 33 TRAINING syntheses only (eval untouched)."""
import itertools, json, sys
import numpy as np
from cnt_autopilot.bayesian.prior import DiameterPosterior, PriorConfig, fit_library
from cnt_autopilot.data.samples import list_samples
from cnt_autopilot.evaluation.truth import truth_quantiles

train = list_samples("train")
lib = fit_library([s.path for s in train])
tq = truth_quantiles("train")

def loo(cfg):
    out = []
    for i, s in enumerate(train):
        post = DiameterPosterior(s.reactor, lib[:i] + lib[i+1:], cfg)
        out.append(np.abs(post.parametric_quantiles() - tq[s.sid]).mean())
    return np.array(out)

res = []
for beta, bc, bo, tau in itertools.product([0.8, 1.0], [0.2, 0.35, 0.6], [1.5, 3.0, 100.0], [0.1, 0.2]):
    cfg = PriorConfig(beta=beta, tau=tau, bandwidth={"catalyst_nm": bc, "temperature_C": bo, "feed": bo, "time_min": bo})
    w = loo(cfg); res.append((w.mean(), np.median(w), beta, bc, bo, tau))
    print(f"beta={beta} bw_cat={bc} bw_other={bo} tau={tau}: LOO mean W1 {w.mean():.3f} median {np.median(w):.3f}", flush=True)
best = min(res); print("BEST", best)
