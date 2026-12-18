"""Training results under the FROZEN estimator: the posterior is recomputed after the fact on the recorded
acquisitions of every training run (the runs were made before tuning), every step, and the frozen stopping rule is
replayed on the autopilot traces with the agent's uncertainty recomputed the same way. Output:
outputs/report/train_frozen_runs.csv (one row per run), train_frozen_curves.json."""
import json, pickle, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "experiments")
from tune_on_train import replay
from cnt_autopilot.active_learning.value import blend_lambda, u_empirical
from cnt_autopilot.config import agent_config
from cnt_autopilot.evaluation.benchmark import adaptive_stop_index
from cnt_autopilot.evaluation.truth import truth_quantiles

cfg = agent_config(); P, S = cfg.prior, cfg.stop
S.adaptive, S.budget_s = True, 1e9
tq = truth_quantiles("train")
rows, curves = [], {}
for d in sorted(Path("outputs/benchmark/train").iterdir(), key=lambda p: int(p.name[1:])):
    for fj in sorted(d.glob("*.json")):
        res = json.loads(fj.read_text()); tr = pickle.load(open(d / (fj.stem + ".trace.pkl"), "rb"))
        idx, out, parts = replay(d.name, tr, P.temper, [P.alpha], every=1, contam=P.contam)
        w1 = out[P.alpha]; ts = [tr[i]["t"] for i in idx]; ns = [len(tr[i]["d"]) for i in idx]
        prior_w1 = float(np.abs(np.asarray(res["prior_quantiles"]) - tq[d.name]).mean())
        row = {"sid": d.name, "policy": res["policy"], "seed": res["seed"], "prior_w1": prior_w1, "w1": w1[-1], "t": ts[-1], "frames": len(tr),
               "n_tubes": ns[-1], "zooms": res["summary"]["by_kind"].get("zoom", 0), "max_dose": res["summary"]["max_dose_e_per_A2"]}
        rows.append(row); curves[f"{d.name}|{res['policy']}|{res['seed']}"] = {"t": ts, "w1": w1, "n": list(range(1, len(w1) + 1)), "prior": prior_w1}
        if res["policy"] == "autopilot":
            rec = []
            for (i, up, de, we, sdall), w in zip(parts, w1):
                n_eff = we.sum() ** 2 / max((we ** 2).sum(), 1e-12) if len(we) else 0
                lam = blend_lambda(n_eff, P.alpha)
                u = (1 - lam) * up + lam * u_empirical(de, we, sdall) if len(de) >= 2 else up
                r = tr[i]; rec.append({"t": r["t"], "d": r["d"], "u_total": u, "best_rate": r["best_rate"], "change": r["change"], "dose": r.get("dose", 0)})
            k, why = adaptive_stop_index(rec, S)
            rows.append({**row, "policy": "autopilot_stop", "w1": w1[k], "t": ts[k], "frames": k + 1, "n_tubes": ns[k], "stop_reason": why})
        print(d.name, fj.stem, round(w1[-1], 3), flush=True)
import pandas as pd
Path("outputs/report").mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv("outputs/report/train_frozen_runs.csv", index=False)
json.dump(curves, open("outputs/report/train_frozen_curves.json", "w"))
