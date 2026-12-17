"""Evaluate cached score files: argmax and Bayes near-hit decision, per level/profile, with the official scorer.

    python scripts/eval_scores.py outputs/scores/val_matcher.npz synth:outputs/synth/val [--tau 50]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cascade_ai.data import theory_names, setup_data
from cascade_ai.evaluate import answers_from_synth, score_preds, report, breakdown
from cascade_ai.posterior import softmax, decide, fit_temperature, LAB


def load_answers(spec):
    setup_data()
    import cascade_hunters as ch
    if spec == "dev":
        a = ch.dev_answers()
        rows = [dict(id=k, level=v["level"], profile=v["profile"], cascade=v["cascade"]) for k, v in a.items()]
        return a, rows
    p = Path(spec[6:])
    p = p if p.is_absolute() else Path(__file__).resolve().parents[1] / p
    rows = json.loads((p / "truth.json").read_text())
    return answers_from_synth(rows), rows


def evaluate(ids, scores, spec, tau=None, verbose=True, key="scores"):
    ans, rows = load_answers(spec)
    names = theory_names()
    y = np.array([names.index(next(r["cascade"] for r in rows if r["id"] == i)) for i in ids])
    if tau is None:
        tau = fit_temperature(scores, y)
    post = softmax(tau * (scores - scores.max(1, keepdims=True)))
    am = {i: dict(theta=LAB[k, 0], eps=LAB[k, 1], w0w1=LAB[k, 2]) for i, k in zip(ids, scores.argmax(1))}
    dec = {i: d for i, d in zip(ids, decide(post))}
    ra, rd = score_preds(am, ans), score_preds(dec, ans)
    if verbose:
        print(f"top-1 class acc {np.mean(scores.argmax(1) == y):.3f}  tau={tau:.1f}  NLL={-np.mean(np.log(post[np.arange(len(y)), y] + 1e-12)):.3f}")
        print("[argmax]\n" + report(ra))
        print("[bayes near-hit decision]\n" + report(rd))
        for k, v in breakdown(dec, ans, rows).items():
            print(f"  {k[0]:7s} {k[1]:14s} {v[0]:.2f} (n={v[1]})")
    return ra, rd, tau, post, y


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("scores"); ap.add_argument("set"); ap.add_argument("--tau", type=float); ap.add_argument("--key", default="scores")
    a = ap.parse_args()
    d = np.load(a.scores)
    evaluate(list(d["ids"]), d[a.key], a.set, a.tau, key=a.key)
