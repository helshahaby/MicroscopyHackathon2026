"""Reconstruct the official-format test set (data/official_test, written by prepare_data.py) and score
it with the UNMODIFIED official evaluate.py command line - proof of starter-kit compatibility.

  python experiments/official_eval.py --method linear
  python experiments/official_eval.py --model outputs/models/sicm_ensemble --name ensemble
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "starter_kit"))

import numpy as np
import pandas as pd
import tifffile

import scar
from gapsense.models.baselines import BASELINES


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method")
    ap.add_argument("--model")
    ap.add_argument("--name")
    a = ap.parse_args(argv)
    name = a.name or a.method
    base = ROOT / "data" / "official_test"
    man = pd.read_csv(base / "manifest.csv")
    out = ROOT / "outputs" / "official_eval" / name
    (out / "recon").mkdir(parents=True, exist_ok=True)
    ens = None
    if a.model:
        from gapsense.uncertainty.ensemble import Ensemble
        ens = Ensemble.from_dir(ROOT / a.model)
        (out / "uncertainty").mkdir(exist_ok=True)
    for r in man.itertuples():
        if (out / "recon" / f"{Path(r.output).stem}.tif").exists() and ens is None:
            continue
        damaged = scar.read_image(base / r.output).astype(np.float64)
        mask = scar.read_image(base / r.mask) > 127          # 255 = missing (official convention)
        if ens is None:
            rec = BASELINES[a.method](damaged, mask)
        else:
            o = ens.predict(damaged, mask)
            rec = o["mean"]
            tifffile.imwrite(out / "uncertainty" / f"{Path(r.output).stem}.tif", o["std"].astype(np.float32))
        tifffile.imwrite(out / "recon" / f"{Path(r.output).stem}.tif", rec.astype(np.float32))
    cmd = [sys.executable, str(ROOT / "starter_kit" / "evaluate.py"), "--manifest", str(base / "manifest.csv"),
           "--recon", str(out / "recon"), "--gt", str(base / "clean"), "--out", str(out / "evaluation.csv")]
    if ens is not None:
        cmd += ["--uncertainty", str(out / "uncertainty")]
    res = subprocess.run(cmd, capture_output=True, text=True)
    (out / "evaluate_stdout.txt").write_text(res.stdout + res.stderr)
    print(res.stdout[-2500:], res.stderr[-800:])
    ev = pd.read_csv(out / "evaluation.csv")
    print(ev.groupby("label")[["PSNR", "SSIM", "Pearson"] + (["coverage_90"] if ens is not None else [])].mean())


if __name__ == "__main__":
    main()
