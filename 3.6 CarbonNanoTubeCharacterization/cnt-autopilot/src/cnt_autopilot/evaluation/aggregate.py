"""Aggregate benchmark runs into tables, learning curves and headline numbers (offline, uses ground truth)."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from cnt_autopilot.evaluation.benchmark import score_run
from cnt_autopilot.evaluation.truth import truth_quantiles
from cnt_autopilot.stopping.rules import StopConfig

POLICY_ORDER = ["autopilot", "fixed", "greedy", "random", "reactor_only"]
LABELS = {"autopilot": "Bayesian CNT Autopilot", "autopilot_stop": "Autopilot (adaptive stop)", "fixed": "Fixed raster protocol",
          "greedy": "Greedy (density + uncertainty)", "random": "Random acquisition", "reactor_only": "Reactor log only"}


def load_runs(root: Path, split: str, alpha: float, stop: StopConfig) -> tuple[pd.DataFrame, dict]:
    """One row per run (policy x seed x sample) with W1 at the budget and, for the autopilot, at the adaptive stop;
    plus the per-run learning curves."""
    tq = truth_quantiles(split)
    rows, curves = [], {}
    for d in sorted((root / split).iterdir(), key=lambda p: int(p.name[1:])):
        for fj in sorted(d.glob("*.json")):
            res = json.loads(fj.read_text())
            with open(d / (fj.stem + ".trace.pkl"), "rb") as fh:
                tr = pickle.load(fh)
            sc = score_run(res, tr, tq[res["sid"]], alpha, stop if res["policy"] == "autopilot" else None)
            s = res["summary"]
            row = {"sid": res["sid"], "policy": res["policy"], "seed": res["seed"], "prior_w1": sc["prior_w1"], "w1": sc["final_w1"],
                   "t": sc["final_t"], "frames": sc["frames"], "n_tubes": sc["curve_n"][-1] if sc["curve_n"] else 0,
                   "surveys": s["by_kind"].get("survey", 0), "zooms": s["by_kind"].get("zoom", 0), "mean_conf": s["mean_conf"],
                   "max_dose": s["max_dose_e_per_A2"], "time_move_s": s["time_move_s"], "time_acquire_s": s["time_acquire_s"]}
            rows.append(row)
            curves[(res["sid"], res["policy"], res["seed"])] = sc
            if res["policy"] == "autopilot" and "stop_w1" in sc:
                rows.append({**row, "policy": "autopilot_stop", "w1": sc["stop_w1"], "t": sc["stop_t"], "frames": sc["stop_frames"],
                             "n_tubes": sc["stop_n"], "stop_reason": sc["stop_reason"]})
        # the reactor-only baseline: the prior of any run of this sample
        if rows and rows[-1]["sid"] == d.name:
            rows.append({"sid": d.name, "policy": "reactor_only", "seed": 0, "prior_w1": rows[-1]["prior_w1"], "w1": rows[-1]["prior_w1"],
                         "t": 0.0, "frames": 0, "n_tubes": 0, "surveys": 0, "zooms": 0, "mean_conf": np.nan, "max_dose": 0.0,
                         "time_move_s": 0.0, "time_acquire_s": 0.0})
    return pd.DataFrame(rows), curves


def curve_on_grid(sc: dict, grid: np.ndarray, x: str = "t") -> np.ndarray:
    """Step-function W1 of one run on a grid of instrument time (x='t') or acquisition count (x='n')."""
    xs = np.asarray(sc["curve_t"]) if x == "t" else np.arange(1, len(sc["curve_w1"]) + 1)
    ys = np.asarray(sc["curve_w1"])
    idx = np.searchsorted(xs, grid, side="right") - 1
    out = np.where(idx >= 0, ys[np.clip(idx, 0, len(ys) - 1)], sc["prior_w1"])
    return out


def mean_curves(curves: dict, grid: np.ndarray, x: str = "t") -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per policy: mean W1 over samples (seeds averaged within sample first) and its standard error."""
    by: dict[str, dict[str, list]] = {}
    for (sid, pol, seed), sc in curves.items():
        by.setdefault(pol, {}).setdefault(sid, []).append(curve_on_grid(sc, grid, x))
    out = {}
    for pol, per in by.items():
        M = np.array([np.mean(v, 0) for v in per.values()])
        out[pol] = (M.mean(0), M.std(0, ddof=1) / np.sqrt(len(M)) if len(M) > 1 else np.zeros(len(grid)))
    return out


def time_to_match(curves: dict, target_policy: str = "fixed", fast_policy: str = "autopilot") -> pd.DataFrame:
    """Per sample: instrument time the fast policy needs to reach the W1 the target policy has at its full budget."""
    rows = []
    sids = sorted({k[0] for k in curves}, key=lambda s: int(s[1:]))
    for sid in sids:
        tgt = [sc for (s, p, _), sc in curves.items() if s == sid and p == target_policy]
        fast = [sc for (s, p, _), sc in curves.items() if s == sid and p == fast_policy]
        if not tgt or not fast:
            continue
        w_target = float(np.mean([sc["curve_w1"][-1] for sc in tgt]))
        t_budget = float(np.mean([sc["curve_t"][-1] for sc in tgt]))
        ts = []
        for sc in fast:
            hit = [t for t, w in zip(sc["curve_t"], sc["curve_w1"]) if w <= w_target]
            ts.append(hit[0] if hit else np.nan)
        rows.append({"sid": sid, "target_w1": w_target, "target_t": t_budget, "fast_t": float(np.nanmean(ts)) if not np.all(np.isnan(ts)) else np.nan})
    return pd.DataFrame(rows)


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    per_sample = df.groupby(["policy", "sid"]).agg(w1=("w1", "mean"), t=("t", "mean"), frames=("frames", "mean"), n_tubes=("n_tubes", "mean"),
                                                   max_dose=("max_dose", "mean"), mean_conf=("mean_conf", "mean")).reset_index()
    g = per_sample.groupby("policy")
    tab = pd.DataFrame({"mean_W1_nm": g.w1.mean(), "median_W1_nm": g.w1.median(), "sem_W1": g.w1.sem(), "mean_time_s": g.t.mean(),
                        "mean_acquisitions": g.frames.mean(), "mean_unique_tubes": g.n_tubes.mean(), "mean_confidence": g.mean_conf.mean(),
                        "max_dose_e_per_A2": g.max_dose.max(), "samples": g.sid.nunique()})
    order = [p for p in ["autopilot_stop", "autopilot", "fixed", "greedy", "random", "reactor_only"] if p in tab.index]
    return tab.loc[order]


def paired_wins(df: pd.DataFrame, a: str, b: str) -> dict:
    """Per-sample paired comparison of mean W1 (a vs b): wins, losses, mean difference, sign-test p."""
    from scipy.stats import binomtest, wilcoxon

    pa = df[df.policy == a].groupby("sid").w1.mean()
    pb = df[df.policy == b].groupby("sid").w1.mean()
    j = pa.index.intersection(pb.index)
    diff = (pa[j] - pb[j]).to_numpy()
    wins, losses = int((diff < 0).sum()), int((diff > 0).sum())
    p_sign = binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else np.nan
    try:
        p_w = float(wilcoxon(diff).pvalue)
    except ValueError:
        p_w = np.nan
    return {"a": a, "b": b, "n": int(len(j)), "wins": wins, "losses": losses, "mean_diff_nm": float(diff.mean()) if len(j) else np.nan,
            "sign_test_p": float(p_sign), "wilcoxon_p": p_w}
