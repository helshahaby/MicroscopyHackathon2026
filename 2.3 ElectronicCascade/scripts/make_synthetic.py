"""Generate a synthetic pseudo-experiment set with the official forward model and our own seed.

    python scripts/make_synthetic.py --n-per-level 100 --seed 1001 --out outputs/synth/val
"""
import argparse, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from cascade_ai.synth import plan, save_set

ap = argparse.ArgumentParser()
ap.add_argument("--n-per-level", type=int, default=100)
ap.add_argument("--seed", type=int, default=1001)
ap.add_argument("--out", default="outputs/synth/val")
a = ap.parse_args()
t = time.time()
rows = save_set(plan(a.n_per_level, a.seed), a.out)
print(f"{len(rows)} items -> {a.out} in {time.time() - t:.0f}s")
