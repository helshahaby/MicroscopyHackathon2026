"""Benchmark report: tables, learning curves, paired tests, plots, official predictions file.

python experiments/make_report.py --split eval      (after experiments/benchmark.py)
Outputs in outputs/report/ and outputs/submission/predictions_<split>.npz (autopilot at its adaptive stop).
"""
import argparse, json, pickle, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
from cnt_autopilot.config import agent_config, load
from cnt_autopilot.evaluation.aggregate import load_runs, mean_curves, paired_wins, summary_table, time_to_match
from cnt_autopilot.evaluation.benchmark import adaptive_stop_index, estimate_from
from cnt_autopilot.reporting.figures import learning_curve_png, per_sample_png, distribution_png
from cnt_autopilot.bayesian.prior import Q
from cnt_autopilot.evaluation.truth import truth_quantiles

ap = argparse.ArgumentParser(); ap.add_argument("--split", default="eval"); ap.add_argument("--root", default="outputs/benchmark")
ap.add_argument("--samples", nargs="*", help="restrict to these samples (reduced benchmark)")
ap.add_argument("--random-seeds", nargs="*", type=int, default=[0], help="random-acquisition seeds in the main table (others: supplementary)")
ap.add_argument("--label", default="", help="scope label printed in the report, e.g. 'REDUCED held-out evaluation'")
a = ap.parse_args()
cfg = agent_config(); stop = cfg.stop; stop.adaptive = True; stop.budget_s = 1e9  # budget already enforced by the runs
alpha = cfg.prior.alpha
out = Path("outputs/report"); out.mkdir(parents=True, exist_ok=True)
df, curves = load_runs(Path(a.root), a.split, alpha, stop)
if a.samples:
    df = df[df.sid.isin(a.samples)]
    curves = {k: v for k, v in curves.items() if k[0] in a.samples}
supp = df[(df.policy == "random") & ~df.seed.isin(a.random_seeds)]
supp.to_csv(out / f"supplementary_runs_{a.split}.csv", index=False)
df = df[~((df.policy == "random") & ~df.seed.isin(a.random_seeds))]
curves = {k: v for k, v in curves.items() if not (k[1] == "random" and k[2] not in a.random_seeds)}
df.to_csv(out / f"runs_{a.split}.csv", index=False)
summ = summary_table(df); summ.to_csv(out / f"summary_{a.split}.csv")
print(summ.round(3).to_string())
piv = df.groupby(["sid", "policy"]).w1.mean().unstack()
piv = piv.loc[sorted(piv.index, key=lambda s: int(s[1:]))]
tt = df[df.policy.isin(["autopilot_stop", "fixed"])].groupby(["sid", "policy"]).t.mean().unstack().add_suffix("_time_s")
nt = df[df.policy.isin(["autopilot_stop", "fixed"])].groupby(["sid", "policy"]).n_tubes.mean().unstack().add_suffix("_tubes")
per = piv.join(tt).join(nt).reset_index(); per.to_csv(out / f"per_sample_{a.split}.csv", index=False)
tests = [paired_wins(df, x, y) for x, y in [("autopilot_stop", "fixed"), ("autopilot_stop", "random"), ("autopilot_stop", "greedy"),
                                             ("autopilot_stop", "reactor_only"), ("autopilot", "fixed"), ("autopilot", "random"), ("autopilot", "greedy"),
                                             ("fixed", "reactor_only")] if x in set(df.policy) and y in set(df.policy)]
pd.DataFrame(tests).to_csv(out / f"paired_tests_{a.split}.csv", index=False)
print(pd.DataFrame(tests).round(4).to_string())
budget = float(df[df.policy == "fixed"].t.max()) if (df.policy == "fixed").any() else 60.0
gt = np.linspace(0, budget, 121); gn = np.arange(0, int(df.frames.max()) + 1)
mc_t, mc_n = mean_curves(curves, gt, "t"), mean_curves(curves, gn, "n")
json.dump({"t": {"grid": gt.tolist(), **{p: {"mean": m.tolist(), "se": s.tolist()} for p, (m, s) in mc_t.items()}},
           "n": {"grid": gn.tolist(), **{p: {"mean": m.tolist(), "se": s.tolist()} for p, (m, s) in mc_n.items()}}}, open(out / f"curves_{a.split}.json", "w"))
learning_curve_png(mc_t, gt, "instrument time (s)", out / f"w1_vs_time_{a.split}.png", f"Accuracy vs simulated instrument time ({a.split}, mean ± s.e. over samples)")
learning_curve_png(mc_n, gn, "acquisitions (frames)", out / f"w1_vs_acquisitions_{a.split}.png", f"Accuracy vs number of acquisitions ({a.split})")
per_sample_png(df, out / f"per_sample_{a.split}.png")
ttm = time_to_match(curves, "fixed", "autopilot"); ttm.to_csv(out / f"time_to_match_fixed_{a.split}.csv", index=False)
frac = (ttm.fast_t / ttm.target_t)

# modality groups (offline, from the truth files): kinds with >= 10 % of tubes; multimodal if the largest/smallest
# median ratio among them exceeds 1.8
from cnt_autopilot.data.samples import get_sample
from cnt_autopilot.evaluation.truth import kinds as truth_kinds
def modality(sid):
    ks = [k for k in truth_kinds(get_sample(a.split, sid).path) if k.weight >= 0.10]
    ds = [k.median_nm for k in ks]
    return "multimodal" if len(ds) > 1 and max(ds) / min(ds) > 1.8 else "unimodal"
df["modality"] = df.sid.map({sid: modality(sid) for sid in df.sid.unique()})
mod = df.groupby(["modality", "policy", "sid"]).w1.mean().groupby(["modality", "policy"]).agg(["mean", "median", "count"]).unstack(0)
mod.to_csv(out / f"modality_{a.split}.csv"); print(mod.round(3).to_string())
# acquisition time saved by adaptive stopping, relative to the fixed protocol's full budget (per sample)
ts = df[df.policy == "autopilot_stop"].groupby("sid").t.mean(); tf = df[df.policy == "fixed"].groupby("sid").t.mean()
j = ts.index.intersection(tf.index)
time_saved_pct = float(100 * (1 - ts[j].sum() / tf[j].sum())) if len(j) else float("nan")
headline = {"split": a.split, "samples": int(df.sid.nunique()), "alpha": alpha,
            **{f"{p}_w1": float(summ.loc[p, "mean_W1_nm"]) for p in summ.index}, **{f"{p}_t": float(summ.loc[p, "mean_time_s"]) for p in summ.index},
            "time_saving_vs_fixed": float(np.nanmedian(frac.fillna(1.0))), "autopilot_reaches_fixed_final_w1_in": int(frac.notna().sum()),
            "time_saved_pct_adaptive_vs_fixed_budget": time_saved_pct,
            "median_time_fraction_to_match_fixed": float(np.nanmedian(frac.fillna(1.0))),
            "budget_s": budget}
json.dump(headline, open(out / f"headline_{a.split}.json", "w"), indent=1)
print(json.dumps(headline, indent=1))

# official predictions file: autopilot (seed 0) at its adaptive stop, every sample of the split
sub = Path("outputs/submission"); sub.mkdir(parents=True, exist_ok=True)
preds = {}
for d in sorted((Path(a.root) / a.split).iterdir(), key=lambda p: int(p.name[1:])):
    f = d / "autopilot_s0.trace.pkl"
    if not f.exists():
        continue
    tr = pickle.load(open(f, "rb")); k, _ = adaptive_stop_index(tr, stop)
    q = estimate_from(tr[k]["pq"].astype(float), tr[k].get("de", tr[k]["d"]), tr[k].get("we", tr[k]["w"]), alpha)
    preds[d.name] = np.interp((np.arange(4000) + 0.5) / 4000, Q, q)
np.savez(sub / f"predictions_{a.split}.npz", **preds)
official = None
if a.split in ("eval", "test"):
    r = subprocess.run([sys.executable, "../ext/tem_cnt_data/score.py", str(sub / f"predictions_{a.split}.npz"), f"../ext/tem_cnt_data/{a.split}"],
                       capture_output=True, text=True)
    if r.returncode == 0:
        per_s = dict(l.split() for l in r.stdout.strip().splitlines()[:-1])
        ran = [float(per_s[s]) for s in preds if s in per_s]
        official = r.stdout.strip().splitlines()[-1]
        if len(ran) < len(per_s):  # score.py scores unpredicted samples as zeros: report the evaluated subset
            official = (f"mean {np.mean(ran):.3f} over the {len(ran)} evaluated samples "
                        f"(score.py's all-{len(per_s)} {official} counts the {len(per_s) - len(ran)} unrun samples as zero predictions)")
    else:
        official = r.stderr[-300:]
    (out / f"official_score_{a.split}.txt").write_text(r.stdout)
    print("official score.py:", official)

# example distributions (a few samples)
tq = truth_quantiles(a.split)
for sid in list(preds)[:25]:
    d = Path(a.root) / a.split / sid
    tr = pickle.load(open(d / "autopilot_s0.trace.pkl", "rb")); res = json.load(open(d / "autopilot_s0.json"))
    k, _ = adaptive_stop_index(tr, stop)
    distribution_png(estimate_from(tr[k]["pq"].astype(float), tr[k].get("de", tr[k]["d"]), tr[k].get("we", tr[k]["w"]), alpha), Q, tr[k]["d"], out / f"dist_{a.split}_{sid}.png",
                     truth_q=tq[sid], prior_q=np.array(res["prior_quantiles"]), title=f"{a.split}/{sid}: estimate at the adaptive stop ({tr[k]['t']:.0f} s)")

md = [f"# CNT Autopilot benchmark: `{a.split}` split" + (f" - {a.label}" if a.label else ""), "",
      f"Samples ({df.sid.nunique()}): {', '.join(sorted(df.sid.unique(), key=lambda x: int(x[1:])))}. Seeds: autopilot "
      f"{sorted(df[df.policy == 'autopilot'].seed.unique().tolist())}, random {a.random_seeds}; fixed and greedy are deterministic. "
      "A subset this small supports no claim of statistical significance; paired tests are descriptive only.", "",
      f"{headline['samples']} samples; every strategy driven on the same real simulator frames (replay cache), budget {budget:.0f} s of instrument time; "
      f"official 1-Wasserstein score (1000 quantiles, reproduced from score.py). Configuration frozen in config/autopilot.toml before this run.", "",
      "## Summary (per-sample means; seeds averaged within sample)", "", summ.round(3).to_markdown(), "",
      "## Paired per-sample comparisons", "", pd.DataFrame(tests).round(4).to_markdown(index=False), "",
      "## Unimodal vs multimodal samples (mean / median W1, nm)", "", mod.round(3).to_markdown(), "",
      f"Acquisition time saved by adaptive stopping vs the fixed protocol's full budget: {time_saved_pct:.1f} %", "",
      f"## Time to match the fixed protocol", "",
      f"Autopilot reaches the W1 that the fixed raster protocol has at its full budget in {headline['autopilot_reaches_fixed_final_w1_in']} of {len(ttm)} samples; "
      f"median fraction of the fixed protocol's time needed: {headline['time_saving_vs_fixed']:.2f} (1.0 where never reached).", "",
      f"Official score.py on outputs/submission/predictions_{a.split}.npz: `{official}`" if official else "", "",
      f"![time](w1_vs_time_{a.split}.png)", "", f"![acq](w1_vs_acquisitions_{a.split}.png)", "", f"![per](per_sample_{a.split}.png)", "",
      "## Per-sample W1 (nm)", "", per.round(3).to_markdown(index=False)]
(out / f"REPORT_{a.split}.md").write_text("\n".join(md), encoding="utf-8")
if a.split == "eval":
    (out / "REPORT.md").write_text("\n".join(md), encoding="utf-8")
print("report written to", out)
