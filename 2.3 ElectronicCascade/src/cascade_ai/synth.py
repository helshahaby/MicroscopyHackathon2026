"""Synthetic pseudo-experiments from the 86 public IPT cascades with the official, public forward model
(`cascade_hunters.forward`), following the documented protocol of `_pseudo_set.py`: 4 distortion profiles x 3 levels,
every effect drawn from 0.7-1.3 x level-scale, random signs. Our own seeds; the secret test seed is never involved.

    python scripts/make_synthetic.py --n-per-level 100 --seed 1001 --out outputs/synth/val
"""
import json
from pathlib import Path
import numpy as np
from .data import setup_data, theory_names, load_theory

setup_data()
from cascade_hunters.forward import make_pseudo, params_for, PROFILES, LEVELS, Grid  # noqa: E402


def one(name, level, profile, seed):
    """One pseudo-experiment, exactly as the official generator would make it (float32 arrays)."""
    r = np.random.default_rng(seed)
    p = params_for(PROFILES[profile], LEVELS[level], r, jitter=(0.7, 1.3))
    pe = make_pseudo(load_theory(name), p, Grid.like("wong2020-low"), r, max_nu_gap=0.151)
    out = {k: pe[k].astype(np.float32).astype(float) for k in ("bias", "gate", "didv", "current")}
    out["truth"] = dict(cascade=name, level=level, profile=profile, params=p, seed=int(seed))
    return out


def plan(n_per_level, seed, names=None, levels=("easy", "medium", "hard")):
    """List of (name, level, profile, item_seed): profiles cycled and shuffled per level, cascades uniform."""
    names = names or theory_names()
    rng = np.random.default_rng(seed)
    out = []
    for level in levels:
        profs = [list(PROFILES)[i % len(PROFILES)] for i in range(n_per_level)]
        rng.shuffle(profs)
        for prof in profs:
            out.append((names[rng.integers(len(names))], level, prof, int(rng.integers(2**31))))
    return out


def save_set(items, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, (name, level, prof, s) in enumerate(items):
        pe = one(name, level, prof, s)
        pid = f"sy_{k:05d}"
        np.savez_compressed(out / f"{pid}.npz", bias=pe["bias"].astype(np.float32), gate=pe["gate"].astype(np.float32),
                            didv=pe["didv"].astype(np.float32))
        rows.append(dict(id=pid, **pe["truth"]))
    (out / "truth.json").write_text(json.dumps(rows, indent=0))
    return rows


def load_set(path):
    path = Path(path)
    rows = json.loads((path / "truth.json").read_text())
    for r in rows:
        d = np.load(path / f"{r['id']}.npz")
        r.update(bias=d["bias"].astype(float), gate=d["gate"].astype(float), didv=d["didv"].astype(float))
    return rows
