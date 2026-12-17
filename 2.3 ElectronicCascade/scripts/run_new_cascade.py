"""Stretch goal: compute a new IPT cascade with tbg-ipt (cloned in ext/tbg-ipt) using the grid's settings
(IPT_TERMS=lmf, T 11.6 K, nu 0..4 step 0.1, maxit 200, fill.py reseeding) at a point outside/between grid nodes.
Cost: ~25 min per cascade on 12 threads. Check first that one grid point is reproduced (--check).

    python scripts/run_new_cascade.py --theta 1.08 --eps 12 --w0w1 0.7
    python scripts/run_new_cascade.py --check          # recompute th1.08_w0.7_eps10 at nu=1.5, compare with the grid
"""
import argparse, os, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ROOT / "data" / "cascade-hunters"))
SRC = ROOT / "ext" / "tbg-ipt" / "src"
ap = argparse.ArgumentParser()
ap.add_argument("--theta", type=float, default=1.08); ap.add_argument("--eps", type=float, default=12.0)
ap.add_argument("--w0w1", type=float, default=0.7); ap.add_argument("--threads", default="12"); ap.add_argument("--check", action="store_true")
a = ap.parse_args()
from cascade_hunters.params import write_params  # noqa: E402

env = dict(os.environ, IPT_NPROC=a.threads, IPT_TERMS="lmf")
P = ROOT / "outputs" / "solver" / "params"; P.mkdir(parents=True, exist_ok=True)
if a.check:
    f = P / "check_th1.08_w0.7_eps10.json"; write_params(f, theta=1.08, eps=10, w0w1=0.7)
    out = ROOT / "outputs" / "solver" / "check_nu1.5.npz"
    subprocess.run([sys.executable, str(SRC / "dmft_ipt.py"), "1.5", "--T", "11.6", "--maxit", "200", "--out", str(out)],
                   env=dict(env, IPT_PARAMS=str(f)), check=True)
    r = np.load(out); Af = -r["Gloc"][:, 8:].imag.sum(1) / np.pi
    g = np.load(Path(os.environ["CASCADE_HUNTERS_DATA"]) / "theory/ipt/th1.08_w0.7_xi10_eps10.npz")
    i = int(np.argmin(abs(g["nu"] - 1.5))); G = g["A_f"][i].astype(float); s = np.abs(r["w"]) <= 100
    print(f"reproduction of the grid point: corr {np.corrcoef(Af[s], G[s])[0, 1]:.5f}, max rel diff {np.abs(Af[s] - G[s]).max() / G[s].max():.4f}")
    sys.exit()
name = f"th{a.theta:.2f}_w{a.w0w1:.1f}_xi10_eps{a.eps:g}"
f = P / f"{name}.json"; write_params(f, theta=a.theta, eps=a.eps, w0w1=a.w0w1)
d = ROOT / "outputs" / "solver" / "runs" / name; d.mkdir(parents=True, exist_ok=True)
with open(str(d) + ".log", "w") as log:
    subprocess.run([sys.executable, str(SRC / "sweep.py"), "--start", "0", "--stop", "4.0", "--step", "0.1", "--T", "11.6",
                    "--dir", str(d), "--maxit", "200"], env=dict(env, IPT_PARAMS=str(f)), stdout=log, stderr=subprocess.STDOUT, check=True)
subprocess.run([sys.executable, str(SRC / "fill.py"), str(d)], env=dict(env, IPT_PARAMS=str(f)), check=True)
print(f"{name}: {len(list(d.glob('nu_*.npz')))} points in {d}")
