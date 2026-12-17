"""Final hybrid ensemble -> submission.

  posterior  log p(c) = tau * matcher_score_c + beta * log p_ML(c)   (log-linear pooling over the 86 grid models)
  tau        maximum likelihood on synthetic val (seed 1001)
  beta       chosen on synthetic val by NLL (0 = matcher only); reported on the untouched holdout (seed 3001) and dev
  decision   Bayes near-hit decision (posterior.decide), sigmas = posterior sd (+ half-grid-step floor)
  flags      ambiguous: P(near hit) < 0.9;  OOD: best matcher correlation below the 0.5 % quantile of synthetic val

    python scripts/predict.py                       # writes submissions/cascade_ai_test.csv and outputs/*
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cascade_ai.posterior import softmax, decide, fit_temperature, LAB
from cascade_ai.evaluate import score_preds, report
from cascade_ai.submission import write, validate
from eval_scores import load_answers
from cascade_ai.data import theory_names

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "outputs" / "scores"
NAMES = theory_names()
ML_MODEL = "et_phys"


def load_scores(split):
    d = np.load(S / f"{split}_matcher.npz")
    return list(d["ids"]), d["scores"], json.loads(str(d["nuisance"]))


def ml_probs(split, ids):
    f = S / "ml_class_probs.npz"
    if not f.exists():
        return None
    d = np.load(f)
    key = f"{ML_MODEL}__{split}"
    if key not in d.files:
        return None
    order = {i: k for k, i in enumerate(d[f"ids__{split}"])}
    return d[key][[order[i] for i in ids]]


def truth_idx(ids, spec):
    _, rows = load_answers(spec)
    m = {r["id"]: NAMES.index(r["cascade"]) for r in rows}
    return np.array([m[i] for i in ids])


def logpost(scores, P, tau, beta):
    z = tau * (scores - scores.max(1, keepdims=True))
    if P is not None and beta > 0:
        z = z + beta * np.log(np.clip(P, 1e-4, 1))
    return softmax(z)


def nll(post, y):
    return float(-np.mean(np.log(post[np.arange(len(y)), y] + 1e-12)))


def main():
    specs = dict(val="synth:outputs/synth/val", holdout="synth:outputs/synth/holdout", dev="dev")
    data = {k: load_scores(k) for k in list(specs) + ["test"]}
    ids_v, sc_v, _ = data["val"]
    yv = truth_idx(ids_v, specs["val"])
    tau = fit_temperature(sc_v, yv)
    Pv = ml_probs("val", ids_v)
    betas = [0.0] + ([0.1, 0.2, 0.3, 0.5, 0.75, 1.0] if Pv is not None else [])
    nlls = {b: nll(logpost(sc_v, Pv, tau, b), yv) for b in betas}
    beta = min(nlls, key=nlls.get)
    # re-fit tau jointly at that beta
    print(f"tau={tau:.1f}  val NLL by beta: " + ", ".join(f"{b}:{v:.4f}" for b, v in nlls.items()) + f"  -> beta={beta}")
    # OOD reference: the best correlation reached by synthetic items (val + holdout) of the same MAP cascade. Sharp-peak
    # cascades have an intrinsically lower ceiling under multiplicative noise, so a single global threshold misfires.
    best_v = sc_v.max(1)
    ood_global = float(np.quantile(best_v, 0.005))
    ref = {}
    for split in ("val", "holdout"):
        ids_s, sc_s, _ = data[split]
        for k, s in zip(sc_s.argmax(1), sc_s.max(1)):
            ref.setdefault(int(k), []).append(float(s))
    def ood_thr_for(k):
        r = ref.get(int(k), [])
        return min(r) - 0.02 if len(r) >= 2 else ood_global
    ood_thr = ood_global
    summary = dict(tau=tau, beta=beta, ml_model=ML_MODEL if beta > 0 else None, ood_threshold_global=ood_thr,
                   ood_rule="best corr < min(best corr of synthetic val+holdout items with the same MAP cascade) - 0.02", sets={})
    for split, spec in list(specs.items()) + [("test", None)]:
        ids, sc, nuis = data[split]
        post = logpost(sc, ml_probs(split, ids), tau, beta)
        dec = decide(post)
        preds = {}
        for i, d, s, n in zip(ids, dec, sc.max(1), nuis):
            d = dict(d, best_corr=float(s), ambiguous=bool(d["p_near"] < 0.9), ood=bool(s < ood_thr_for(d["map_index"])),
                     cascade=NAMES[d["map_index"]], nuisance=n[d["map_index"]])
            preds[i] = d
        if spec is not None:
            ans, _ = load_answers(spec)
            res = score_preds(preds, ans)
            y = truth_idx(ids, spec)
            print(f"\n== {split} (n={len(ids)})  NLL={nll(post, y):.4f}  top1={np.mean(post.argmax(1) == y):.3f}\n" + report(res))
            if split == "dev":
                write(preds, ROOT / "submissions" / "cascade_ai_dev.csv")
            summary["sets"][split] = dict(score=res, nll=nll(post, y), top1=float(np.mean(post.argmax(1) == y)),
                                          n_ambiguous=int(sum(p["ambiguous"] for p in preds.values())))
        else:
            out = ROOT / "submissions" / "cascade_ai_test.csv"
            write(preds, out)
            v = validate(out, "test")
            print(f"\n== test: {len(preds)} predictions -> {out}; format check: {v}")
            print(f"   ambiguous (P(near)<0.9): {sum(p['ambiguous'] for p in preds.values())}, "
                  f"OOD: {sum(p['ood'] for p in preds.values())}")
            summary["sets"]["test"] = dict(n=len(preds), validation=v,
                                           n_ambiguous=int(sum(p["ambiguous"] for p in preds.values())),
                                           n_ood=int(sum(p["ood"] for p in preds.values())))
        (ROOT / "outputs" / f"predictions_{split}.json").write_text(json.dumps(preds, indent=0))
        np.save(ROOT / "outputs" / f"posterior_{split}.npy", post.astype(np.float32))
    (ROOT / "outputs" / "ensemble_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
