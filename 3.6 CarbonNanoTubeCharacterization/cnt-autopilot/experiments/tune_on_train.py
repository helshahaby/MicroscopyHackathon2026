"""Tune the estimator (blend alpha, likelihood temper) and the adaptive-stopping thresholds on TRAINING traces only.

For every training run (all strategies, all seeds) the posterior is recomputed after the fact from the logged
evidence (diameters, sds, weights, censored detections) under each (alpha, temper), and the official W1 is
evaluated after every acquisition. Objective for the estimator: mean over runs of (area under the W1-vs-time curve
/ budget + final W1). Stopping thresholds are then chosen on the autopilot traces, with the agent's uncertainty
recomputed under the chosen estimator, by minimising mean W1 at the stop + KAPPA * mean time at the stop
(KAPPA = 0.002 nm/s: 1 nm of W1 is worth 500 s of microscope time).

python experiments/tune_on_train.py            # report
python experiments/tune_on_train.py --write    # also write config/autopilot.toml
"""
import itertools, json, pickle, sys, time
from pathlib import Path
import numpy as np
from cnt_autopilot.active_learning.value import blend_lambda, u_empirical
from cnt_autopilot.bayesian.prior import DiameterPosterior, PriorConfig, Q
from cnt_autopilot.data.samples import get_sample
from cnt_autopilot.evaluation.benchmark import adaptive_stop_index, library_for
from cnt_autopilot.evaluation.truth import truth_quantiles
from cnt_autopilot.stopping.rules import StopConfig

KAPPA = 0.002
ALPHAS = [2, 5, 10, 20, 40, 80, 1e9]
TEMPERS = [0.3, 0.5, 1.0]
CONTAMS = [0.0, 0.05, 0.15]
root = Path("outputs/benchmark/train")
tq = truth_quantiles("train")


def evidence(r):
    d, sd, w = r["d"], r["sd"], r["w"]
    wc = r.get("wc", np.zeros(0)); lim = r.get("wc_lim", np.full(len(wc), 6.0))
    tot = w.sum() + wc.sum()
    k = (len(w) + len(wc)) / tot if tot > 0 else 1.0
    return d, sd, w, wc, lim, k


def replay(sid, trace, temper, alphas, every=1, contam=0.0):
    """W1 per step for each alpha, and the agent's uncertainty per step (for the chosen alpha later)."""
    s = get_sample("train", sid)
    post = DiameterPosterior(s.reactor, library_for("train", sid), PriorConfig(temper=temper, contam=contam))
    out = {a: [] for a in alphas}
    parts = []
    idx = list(range(0, len(trace), every))
    if idx[-1] != len(trace) - 1:
        idx.append(len(trace) - 1)
    for i in idx:
        r = trace[i]
        d, sd, w, wc, lim, k = evidence(r)
        if len(d) or len(wc):
            post.update(d, w * k, s_meas=np.maximum(sd / np.maximum(d, 0.3), 0.02), censored_w=wc * k, censor_nm=lim)
        else:
            post.update(np.zeros(0))
        pq = post.parametric_quantiles()
        # empirical incl. imputation of censored detections (as Agent.empirical)
        w_eff = w * post.inlier_prob(d, np.maximum(sd / np.maximum(d, 0.3), 0.02)) if contam > 0 and len(d) else w
        de, we = list(d), list(w_eff)
        for w_i, D in zip(wc, lim):
            F = float(np.interp(D, pq, Q, left=0.0, right=1.0))
            if F > 1e-3:
                de += list(np.interp(np.array([0.1, 0.3, 0.5, 0.7, 0.9]) * F, Q, pq)); we += [w_i / 5] * 5
        de, we = np.array(de), np.array(we)
        up = post.expected_w1_uncertainty()
        parts.append((i, up, de, we, np.r_[sd, np.full(len(de) - len(sd), 0.5)]))
        for a in alphas:
            if len(de):
                o = np.argsort(de); cw = np.cumsum(we[o]); cw = (cw - 0.5 * we[o]) / cw[-1]
                eq = np.interp(Q, cw, de[o]); n_eff = we.sum() ** 2 / max((we ** 2).sum(), 1e-12)
                lam = blend_lambda(n_eff, a); est = np.sort((1 - lam) * pq + lam * eq)
            else:
                est = pq
            out[a].append(float(np.abs(est - tq[sid]).mean()))
    return idx, out, parts


def main():
    runs = {}
    for d in sorted(root.iterdir(), key=lambda p: int(p.name[1:])):
        for f in sorted(d.glob("*.trace.pkl")):
            runs[(d.name, f.name.replace(".trace.pkl", ""))] = pickle.load(open(f, "rb"))
    print(f"{len(runs)} training runs from {len({k[0] for k in runs})} samples", flush=True)
    t0 = time.time()
    res = {}  # (temper, alpha) -> list of (area, final)
    cache = {}
    for temper, contam in itertools.product(TEMPERS, CONTAMS):
        for (sid, tag), tr in runs.items():
            if not tr:
                continue
            idx, out, parts = replay(sid, tr, temper, ALPHAS, every=3, contam=contam)
            ts = np.array([tr[i]["t"] for i in idx])
            for a in ALPHAS:
                w = np.array(out[a])
                # area under the step curve over [0, T] (prior W1 before the first step is not counted: same for all)
                area = float(np.sum(w[:-1] * np.diff(ts)) / max(ts[-1] - ts[0], 1e-9)) if len(w) > 1 else w[-1]
                res.setdefault((temper, contam, a), []).append((sid, area, w[-1]))
        print(f"temper {temper} contam {contam} done ({time.time() - t0:.0f}s)", flush=True)

    def per_sample_mean(v, k):  # average runs within a sample first, then over samples (no sample dominates)
        by = {}
        for sid, area, fin in v:
            by.setdefault(sid, []).append((area, fin)[k])
        return float(np.mean([np.mean(x) for x in by.values()]))
    rows = sorted(((per_sample_mean(v, 0) + per_sample_mean(v, 1), per_sample_mean(v, 0), per_sample_mean(v, 1), t, c, a)
                   for (t, c, a), v in res.items()))
    print("estimator settings (objective = mean over samples of [area-under-curve + final W1]):")
    for r in rows[:10]:
        print(f"  temper={r[3]:<4} contam={r[4]:<5} alpha={r[5]:<8g} objective={r[0]:.4f}  mean-curve W1={r[1]:.4f}  final W1={r[2]:.4f}")
    base = [r for r in rows if r[3] == 1.0 and r[4] == 0.0 and r[5] == 40][0]
    print(f"  (untuned default temper=1 contam=0 alpha=40: objective={base[0]:.4f} curve={base[1]:.4f} final={base[2]:.4f})")
    # leave-one-sample-out check of the choice (is the winner stable when any one sample is dropped?)
    sids = sorted({x[0] for v in res.values() for x in v})
    winners = []
    for drop in sids:
        sub = sorted(((np.mean([np.mean([a for s2, a, f in v if s2 == s]) + np.mean([f for s2, a, f in v if s2 == s]) for s in sids if s != drop]), t, c, a)
                      for (t, c, a), v in res.items()))
        winners.append(sub[0][1:])
    print("leave-one-sample-out winners:", winners)
    _, _, _, temper, contam, alpha = rows[0]

    # stopping thresholds on autopilot traces, uncertainty recomputed under the chosen estimator
    ap = {k: v for k, v in runs.items() if k[1].startswith("autopilot")}
    seqs = {}
    for (sid, tag), tr in ap.items():
        idx, out, parts = replay(sid, tr, temper, [alpha], every=1, contam=contam)
        rec = []
        for (i, up, de, we, sdall), w1 in zip(parts, out[alpha]):
            n_eff = we.sum() ** 2 / max((we ** 2).sum(), 1e-12) if len(we) else 0
            lam = blend_lambda(n_eff, alpha)
            u = (1 - lam) * up + lam * u_empirical(de, we, sdall) if len(de) >= 2 else up
            r = tr[i]
            rec.append({"t": r["t"], "d": r["d"], "u_total": u, "best_rate": r["best_rate"], "change": r["change"], "dose": r.get("dose", 0), "w1": w1})
        seqs[(sid, tag)] = rec
    grid = itertools.product([0.05, 0.1, 0.15, 0.25, 0.4], [1e-4, 3e-4, 1e-3, 3e-3, 1e-2], [3, 5, 8], [5, 10, 20])
    srows = []
    for u, rate, pat, mt in grid:
        cfg = StopConfig(budget_s=1e9, adaptive=True, u_target=u, min_value_rate=rate, patience=pat, min_tubes=mt)
        ws, ts = [], []
        for rec in seqs.values():
            k, _ = adaptive_stop_index(rec, cfg)
            ws.append(rec[k]["w1"]); ts.append(rec[k]["t"])
        srows.append((np.mean(ws) + KAPPA * np.mean(ts), np.mean(ws), np.mean(ts), u, rate, pat, mt))
    srows.sort()
    full_w = np.mean([rec[-1]["w1"] for rec in seqs.values()]); full_t = np.mean([rec[-1]["t"] for rec in seqs.values()])
    print(f"stopping (autopilot traces, n={len(seqs)}); run-to-budget: W1 {full_w:.4f} at {full_t:.1f} s, J={full_w + KAPPA * full_t:.4f}")
    for r in srows[:8]:
        print("  J={:.4f} W1={:.4f} t={:.1f}s  u_target={} min_rate={:g} patience={} min_tubes={}".format(*r))
    _, w, t, u, rate, pat, mt = srows[0]
    summary = {"estimator": {"temper": temper, "contam": contam, "alpha": alpha, "top": rows[:10], "default": base, "loso_winners": winners},
               "stopping": {"u_target": u, "min_value_rate": rate, "patience": pat, "min_tubes": mt, "W1_at_stop": w, "t_at_stop": t,
                            "run_to_budget": {"W1": full_w, "t": full_t}, "top": srows[:10]},
               "kappa": KAPPA, "n_runs": len(runs), "samples": sorted({k[0] for k in runs}, key=lambda s: int(s[1:]))}
    Path("outputs/tuning_train.json").write_text(json.dumps(summary, indent=1, default=float))
    if "--write" in sys.argv:
        import re
        cfg_path = Path("config/autopilot.toml")
        txt = cfg_path.read_text()
        def setv(txt, key, val, comment):
            return re.sub(rf"(?m)^{key} = .*$", f"{key} = {val}  # {comment}", txt, count=1)
        txt = setv(txt, "alpha", f"{alpha:g}", "tuned on training traces (experiments/tune_on_train.py)")
        txt = setv(txt, "temper", f"{temper:g}", "tuned on training traces")
        if re.search(r"(?m)^contam = ", txt):
            txt = setv(txt, "contam", f"{contam:g}", "tuned on training traces")
        else:
            txt = re.sub(r"(?m)^(temper = .*)$", lambda m: m.group(1) + f"\ncontam = {contam:g}  # tuned on training traces", txt, count=1)
        txt = setv(txt, "u_target", f"{u:g}", "tuned on training autopilot traces")
        txt = setv(txt, "min_value_rate", f"{rate:g}", "tuned on training autopilot traces")
        txt = setv(txt, "patience", f"{pat}", "tuned on training autopilot traces")
        txt = setv(txt, "min_tubes", f"{mt}", "tuned on training autopilot traces")
        txt = txt.replace("STATUS: DRAFT (not frozen)", "STATUS: FROZEN after training-only tuning")
        cfg_path.write_text(txt)
        print("wrote", cfg_path)

if __name__ == "__main__":
    main()
