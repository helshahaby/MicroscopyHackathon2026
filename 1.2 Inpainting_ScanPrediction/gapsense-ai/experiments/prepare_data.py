"""Milestones 1-2: catalog the dataset, verify the split has no leakage, build the training mask
bank, and export an official-format scarred test set (scar.py conventions + manifest.csv) so the
unmodified official evaluate.py can score our reconstructions.

  python experiments/prepare_data.py
"""
from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "starter_kit"))

import numpy as np
import pandas as pd

import scar  # official
from gapsense.data.catalog import build_catalog, leakage_report, load_image, load_raw, to_2d
from gapsense.data.patches import MaskBank
from gapsense.masking.masks import make_mask


def case_seed(file, pattern, fraction):
    return zlib.crc32(f"{file}|{pattern}|{fraction:.2f}".encode()) & 0x7FFFFFFF


def export_official(cat, out, specs):
    """specs: list of (pattern, fraction). Writes clean/ (2-D, original dtype), scarred images,
    masks/ (255 = missing) and manifest.csv in the starter-kit format."""
    (out / "clean").mkdir(parents=True, exist_ok=True)
    rows = []
    for r in cat.itertuples():
        raw = to_2d(load_raw(r.path))
        stem = Path(r.file).stem.replace(" ", "_").replace("(", "").replace(")", "").replace(".gwy16bit", "").replace(".gwy", "")
        clean_path = scar.write_image(out / "clean" / f"{stem}.tif", raw)
        for pat, f in specs:
            mask = make_mask(raw.shape, pat, f, seed=case_seed(r.file, pat, f))
            dam = scar.apply_scar(raw, mask, fill="black")
            name = f"{stem}__{pat}_{int(f*100)}"
            saved = scar.write_image(out / f"{name}.tif", dam)
            mp = scar.write_image(out / "masks" / f"{name}_mask.png", mask.astype(np.uint8) * 255)
            rows.append(dict(source=str(Path("clean") / clean_path.name), output=saved.name,
                             mask=f"masks/{mp.name}", label=f"{pat}_{int(f*100)}", seed=case_seed(r.file, pat, f),
                             coverage=round(float(mask.mean()), 5), dtype=str(dam.dtype), fill="black",
                             scars=json.dumps([[pat, {"fraction": f}]]), catalog_file=r.file, sequence=r.sequence))
    pd.DataFrame(rows).to_csv(out / "manifest.csv", index=False)
    return len(rows)


def main():
    (ROOT / "data").mkdir(exist_ok=True)
    cat = build_catalog(ROOT / "data" / "raw" / "Images")
    cat.drop(columns=["path"]).to_csv(ROOT / "data" / "catalog.csv", index=False)
    print(cat.groupby(["split", "sequence"]).agg(n=("file", "size"), h=("height", "first"), w=("width", "first"),
                                                 dtype=("dtype", "first"), temporal=("temporal", "first")))
    assert (cat.split != "unassigned").all(), cat[cat.split == "unassigned"].file.tolist()
    rgb = cat[cat.rgb_identical.notna()]
    print(f"RGB files with identical channels: {int(rgb.rgb_identical.astype(bool).sum())}/{len(rgb)}")

    rep = leakage_report(cat)
    rep.to_csv(ROOT / "data" / "leakage_report.csv", index=False)
    print("\nCross-split leakage check (max normalised correlation, 48x48):\n", rep.to_string(index=False))

    MaskBank.get(ROOT / "data" / "mask_bank_128.npz", n=6000, size=128)
    print("mask bank ready")

    test = cat[cat.split == "test"]
    n = export_official(test, ROOT / "data" / "official_test",
                        [("random_lines", 0.6), ("regular_lines", 0.6), ("mixed", 0.4), ("pixel_runs", 0.4)])
    print(f"official-format test set: {n} scarred images -> data/official_test/manifest.csv")


if __name__ == "__main__":
    main()
