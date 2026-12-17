"""Ground truth and the official score. OFFLINE ONLY: evaluation, training of priors, calibration studies.

Reproduces `tem_cnt_data/score.py` exactly: truth quantiles at q = (k + 0.5)/1000 drawn from the weighted lognormal
mixture of every `[[cnt.kind]]` (floored at 0.4 nm) with one `default_rng(0)` stream consumed in the official sample
order; the score is mean |quantile(est, q) - truth_q| per sample, then averaged. An empty/missing estimate scores as
zeros (as in score.py).
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from cnt_autopilot.data.samples import data_root

Q = (np.arange(1000) + 0.5) / 1000


@dataclass(frozen=True)
class Kind:
    weight: float
    median_nm: float
    sigma: float
    walls: tuple[int, int]
    bundle: tuple[float, float]


def kinds(path: Path) -> list[Kind]:
    out = []
    for c in tomllib.loads(path.read_text(encoding="utf-8"))["cnt"]:
        for k in c["kind"]:
            out.append(Kind(k["weight"], k["d"][0], k["d"][1], tuple(k["walls"]), tuple(k.get("bundle", (0.0, 0.0)))))
    return out


def field_params(path: Path) -> dict:
    """Density, clumping, length of the first [[cnt]] block (offline analysis only)."""
    c = tomllib.loads(path.read_text(encoding="utf-8"))["cnt"][0]
    return {"density": c["density"], "clump": c.get("clump"), "length": c["length"]}


def _truth_q(path: Path, rng: np.random.Generator, n: int = 200_000) -> np.ndarray:
    ks = kinds(path)
    w = np.array([k.weight for k in ks])
    median = np.array([k.median_nm for k in ks])
    sigma = np.array([k.sigma for k in ks])
    i = rng.choice(len(w), n, p=w / w.sum())
    return np.quantile(np.maximum(median[i] * np.exp(sigma[i] * rng.standard_normal(n)), 0.4), Q)


@lru_cache(maxsize=8)
def truth_quantiles(split: str, root: str | None = None) -> dict[str, np.ndarray]:
    """Official truth quantiles for every sample of `split`, same RNG stream and order as score.py."""
    folder = Path(root) if root else data_root() / split
    files = sorted(folder.glob("*.toml"), key=lambda f: int(f.stem[1:]))
    rng = np.random.default_rng(0)
    return {f.stem: _truth_q(f, rng) for f in files}


def w1(est: np.ndarray | list | None, truth_q: np.ndarray) -> float:
    """Official per-sample distance: mean |quantile(est) - truth| over the 1000 quantiles."""
    if est is None or len(est) == 0:
        return float(np.abs(0 - truth_q).mean())
    return float(np.abs(np.quantile(np.asarray(est, float), Q) - truth_q).mean())


def score(estimates: dict[str, np.ndarray], split: str) -> dict[str, float]:
    """Per-sample official distances and 'mean' over every sample of the split (missing ones score as zeros)."""
    tq = truth_quantiles(split)
    res = {s: w1(estimates.get(s), q) for s, q in tq.items()}
    res["mean"] = float(np.mean(list(res.values())))
    return res


def sample_truth(path: Path, n: int, seed: int = 0) -> np.ndarray:
    """A draw of `n` true outer diameters (nm) for offline studies."""
    ks = kinds(path)
    rng = np.random.default_rng(seed)
    w = np.array([k.weight for k in ks])
    i = rng.choice(len(ks), n, p=w / w.sum())
    med = np.array([k.median_nm for k in ks])[i]
    sig = np.array([k.sigma for k in ks])[i]
    return np.maximum(med * np.exp(sig * rng.standard_normal(n)), 0.4)
