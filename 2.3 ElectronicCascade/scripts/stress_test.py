"""Robustness beyond the documented levels: distortion scale x3 (1.5 x 'hard') on the miscalibrated and mixed profiles,
plus isolated single families at x3. Baseline vs calibration-aware matcher, near-hit rate (official criterion).

    python scripts/stress_test.py --n 40
"""
import argparse, json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
ROOT = Path(__file__).resolve().parents[1]
_M = _B = None


def _init():
    global _M, _B
    from cascade_ai.matcher import Matcher
    from cascade_hunters.baseline import Baseline
    _M, _B = Matcher(), Baseline()


def _make(name, fams, scale, seed):
    from cascade_ai.data import load_theory
    from cascade_hunters.forward import make_pseudo, params_for, Grid
    r = np.random.default_rng(seed)
    p = params_for(fams, scale, r, jitter=(0.7, 1.3))
    return make_pseudo(load_theory(name), p, Grid.like("wong2020-low"), r, max_nu_gap=0.151)


def _work(job):
    tag, name, fams, scale, seed = job
    from cascade_ai.data import labels_array, theory_names
    pe = _make(name, fams, scale, seed)
    lab = labels_array(); names = theory_names()
    k = int(np.argmax(_M.fit(pe["didv"], pe["gate"])["scores"]))
    b = _B.predict(pe["didv"], pe["gate"])
    t = lab[names.index(name)]
    near = lambda th, ep, w: abs(th - t[0]) <= 0.021 and abs(ep - t[1]) <= 1.0001 and abs(w - t[2]) < 1e-6
    return tag, near(*lab[k]), near(b["theta"], b["eps"], b["w0w1"])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=40); ap.add_argument("--scale", type=float, default=3.0)
    a = ap.parse_args()
    from cascade_ai.data import setup_data, theory_names
    setup_data()
    from cascade_hunters.forward import PROFILES
    names = theory_names(); rng = np.random.default_rng(4242)
    groups = {"miscalibrated x3": PROFILES["miscalibrated"], "mixed x3": PROFILES["mixed"],
              "gate calibration x3": ["gate calibration"], "gate nonlinearity x3": ["gate nonlinearity"],
              "tip gating x3": ["tip gating"], "energy resolution x3": ["energy resolution", "nu inhomogeneity", "c weight at tip"]}
    jobs = [(g, names[rng.integers(len(names))], f, a.scale, int(rng.integers(2**31))) for g, f in groups.items() for _ in range(a.n)]
    with ProcessPoolExecutor(3, initializer=_init) as ex:
        res = list(ex.map(_work, jobs, chunksize=4))
    out = {}
    for g in groups:
        r = [(m, b) for t, m, b in res if t == g]
        out[g] = dict(n=len(r), matcher=float(np.mean([m for m, _ in r])), baseline=float(np.mean([b for _, b in r])))
        print(f"{g:24s} n={len(r)}  matcher {out[g]['matcher']:.2f}   baseline {out[g]['baseline']:.2f}")
    (ROOT / "outputs" / "stress_test.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
