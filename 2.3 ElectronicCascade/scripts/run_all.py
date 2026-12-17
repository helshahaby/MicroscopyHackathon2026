"""End-to-end pipeline, from a clean checkout with the dataset in data/cascade-hunters (scripts/download_data.py).

    python scripts/run_all.py            # ~25 min on 4 cores
    python scripts/run_all.py --skip-ml --skip-real
"""
import argparse, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ROOT / "data" / "cascade-hunters"))
PY = sys.executable


def run(*args):
    print("\n$ python " + " ".join(args), flush=True)
    subprocess.run([PY, *args], cwd=ROOT, check=True)


ap = argparse.ArgumentParser()
ap.add_argument("--skip-ml", action="store_true"); ap.add_argument("--skip-real", action="store_true")
ap.add_argument("--workers", default="4")
a = ap.parse_args()
w = ["--workers", a.workers]
# 1. synthetic validation sets (official forward model, own seeds)
run("scripts/make_synthetic.py", "--n-per-level", "100", "--seed", "1001", "--out", "outputs/synth/val")
run("scripts/make_synthetic.py", "--n-per-level", "100", "--seed", "3001", "--out", "outputs/synth/holdout")
# 2. calibration-aware matcher scores
for s, o in (("synth:outputs/synth/val", "val"), ("synth:outputs/synth/holdout", "holdout"), ("dev", "dev"), ("test", "test")):
    run("scripts/run_matcher.py", "--set", s, "--out", f"outputs/scores/{o}_matcher.npz", *w)
run("scripts/baseline_eval.py")
# 3. ML model zoo (features + training)
if not a.skip_ml:
    run("scripts/build_features.py", "--gen", "1000", "--seed", "2001", "--out", "outputs/features/train.npz", *w)
    for s, o in (("synth:outputs/synth/val", "val"), ("synth:outputs/synth/holdout", "holdout"), ("dev", "dev"), ("test", "test")):
        run("scripts/build_features.py", "--set", s, "--out", f"outputs/features/{o}.npz", *w)
    run("scripts/train_ml.py")
# 4. ensemble + submission (validated)
run("scripts/predict.py")
run("scripts/stress_test.py", "--n", "40")
# 5. real experiments
if not a.skip_real:
    run("scripts/fit_real.py")
    run("scripts/solver_bias.py")
    if (ROOT / "outputs" / "solver" / "runs" / "th1.08_w0.7_xi10_eps12").exists():   # stretch run: see README (needs tbg-ipt, ~25 min)
        run("scripts/beyond_grid.py")
run("scripts/make_notebook.py")
print("\nall done: submissions/cascade_ai_test.csv")
