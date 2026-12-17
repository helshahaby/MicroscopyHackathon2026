"""Evaluation with the official scorer (cascade_hunters.score.score, unmodified)."""
import csv
import numpy as np
from .data import setup_data, theory_table

setup_data()
from cascade_hunters.score import score as official_score, report  # noqa: E402

_LAB = {r["name"]: r for r in theory_table()}


def answers_from_synth(rows):
    return {r["id"]: dict(level=r["level"], theta=_LAB[r["cascade"]]["theta"], eps=_LAB[r["cascade"]]["eps"],
                          w0w1=_LAB[r["cascade"]]["w0w1"]) for r in rows}


def score_preds(preds, answers):
    """preds: dict id -> dict(theta, eps, w0w1[, theta_sigma, eps_sigma, w0w1_sigma])."""
    return official_score(preds, answers)


def near_hit(p, a):
    return (abs(float(p["theta"]) - float(a["theta"])) <= 0.021 and abs(float(p["eps"]) - float(a["eps"])) <= 1.0001
            and abs(float(p["w0w1"]) - float(a["w0w1"])) < 1e-6)


def write_csv(preds, path, sigmas=True):
    cols = ["id", "theta", "eps", "w0w1"] + (["theta_sigma", "eps_sigma", "w0w1_sigma"] if sigmas else [])
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for pid in sorted(preds):
            p = preds[pid]
            w.writerow([pid] + [_fmt(p[c]) for c in cols[1:]])


def _fmt(x):
    return f"{float(x):.4f}".rstrip("0").rstrip(".") if abs(float(x)) >= 1e-4 else f"{float(x):.6f}"


def breakdown(preds, answers, rows=None):
    """Near-hit rate per (level, profile) for synthetic sets (rows carry the profile)."""
    out = {}
    for r in rows or []:
        k = (r["level"], r["profile"])
        out.setdefault(k, []).append(near_hit(preds[r["id"]], answers[r["id"]]))
    return {k: (np.mean(v), len(v)) for k, v in sorted(out.items())}
