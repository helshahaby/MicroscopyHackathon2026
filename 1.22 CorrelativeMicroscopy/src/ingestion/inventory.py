"""Recursive dataset inventory.

Walks the extracted raw data directory and records, for every file: material, field, modality guess,
format, shape, dtype, value statistics, NaN count, units, physical extent and pixel size from the
JSON sidecar.  Nothing in the raw directory is modified.
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .metadata import (geometry_from_sidecar, load_json, name_from_sidecar, region_correlated_flag,
                       units_from_sidecar)

MATERIAL_ROOTS = {
    "FusionScope_Hackathon_Brass_Dataset_20261202": "brass",
    "FusionScope_Hackathon_Polymer_Dataset_20261202": "polymer",
    "Wire_Dataset": "superconducting_wire",
    "Wire_EDS_Supplement_20261215": "superconducting_wire_supplement",
}

# Arrays above this many elements are summarised from a strided subsample (stats flagged as such).
_FULL_STATS_LIMIT = 30_000_000


def _modality(rel: str) -> str:
    r = rel.lower()
    name = Path(r).name
    if "preview" in r or name.endswith((".png", ".webp")):
        return "preview_image"
    if name.endswith(".fsexp"):
        return "native_container"
    if "mask" in name:
        return "registration_mask"
    if "bsd_height" in name or "shape_from_shading" in name:
        return "BSD_height_reconstruction"
    if "composition" in name and ("bsd" in r or "sem_bsd" in r):
        return "BSD_composition_reconstruction"
    if "bsd" in name:
        return "BSD_quadrant"
    if "fire" in name:
        return "AFM_FIRE"
    if "afm" in name and "phase" in name:
        return "AFM_phase"
    if "afm" in name:
        return "AFM_topography"
    if name.startswith(("se_", "sem_")) or "sem_se" in name or "secondary" in name:
        return "SEM_SE"
    if "spectral_cube" in name or name == "spectra.npz":
        return "EDS_spectrum_image"
    if "point_spectrum" in r:
        return "EDS_point_spectrum"
    if "spectrum" in name or "energy" in name or name.startswith("eds_") and name.endswith(".npy"):
        return "EDS_spectrum_aux"
    if "eds" in name or "element_map" in name:
        return "EDS_element_map"
    if name.endswith(".json"):
        return "metadata"
    if name.endswith((".md", ".ipynb", ".py", ".txt", ".csv")):
        return "documentation_or_aux"
    return "other"


def _field(rel: str) -> str:
    parts = Path(rel).parts
    for key in ("broad_area", "fine_area", "ring1_200um", "ring2_440um", "point_spectrum", "survey",
                "optional_survey"):
        if key in parts:
            return key
    n = Path(rel).name
    for tag in ("20um", "60um", "700um"):
        if f"_{tag}_" in n:
            return f"field_{tag}"
    return "main"


def _stats(a: np.ndarray) -> dict[str, Any]:
    sub = False
    if a.size > _FULL_STATS_LIMIT:
        step = int(np.ceil(a.size / _FULL_STATS_LIMIT))
        a = a.reshape(-1)[::step]
        sub = True
    if a.dtype.kind not in "fiub":
        return {}
    af = a.astype(np.float64, copy=False)
    finite = np.isfinite(af)
    out = {"nan_count": int((~finite).sum()) if not sub else None, "stats_subsampled": sub}
    if finite.any():
        v = af[finite]
        out.update(min=float(v.min()), max=float(v.max()), mean=float(v.mean()), std=float(v.std()))
    return out


def _npy_header(fobj) -> tuple[tuple, str]:
    version = np.lib.format.read_magic(fobj)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(fobj)
    else:
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(fobj)
    return shape, str(dtype)


def _inspect_array_file(p: Path) -> dict[str, Any]:
    ext = p.suffix.lower()
    info: dict[str, Any] = {}
    try:
        if ext in (".tif", ".tiff"):
            import tifffile
            a = tifffile.imread(p)
            info.update(shape=list(a.shape), dtype=str(a.dtype), **_stats(a))
        elif ext == ".npy":
            a = np.load(p, mmap_mode="r", allow_pickle=False)
            info.update(shape=list(a.shape), dtype=str(a.dtype), **_stats(np.asarray(a)))
        elif ext == ".npz":
            members = {}
            with zipfile.ZipFile(p) as z:
                for zi in z.infolist():
                    if zi.filename.endswith(".npy"):
                        with z.open(zi) as f:
                            shape, dt = _npy_header(f)
                        members[zi.filename[:-4]] = {"shape": list(shape), "dtype": dt}
            info.update(npz_members=members)
        elif ext in (".png", ".webp", ".jpg"):
            from PIL import Image
            with Image.open(p) as im:
                info.update(shape=[im.height, im.width], dtype=f"image/{im.mode}")
        elif ext == ".csv":
            df = pd.read_csv(p, nrows=5)
            n = sum(1 for _ in open(p, encoding="utf-8", errors="ignore")) - 1
            info.update(shape=[n, df.shape[1]], dtype="csv", csv_columns=list(df.columns))
    except Exception as e:  # report, never hide
        info["read_error"] = f"{type(e).__name__}: {e}"
    return info


def _sidecar_for(p: Path) -> Path | None:
    s = p.with_suffix(".json")
    return s if s.exists() and s != p else None


def build_inventory(raw_root: Path) -> list[dict[str, Any]]:
    raw_root = Path(raw_root)
    rows = []
    for p in sorted(raw_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(raw_root).as_posix()
        top = rel.split("/")[0]
        row: dict[str, Any] = {
            "material": MATERIAL_ROOTS.get(top, "unknown"),
            "relative_path": rel,
            "file_name": p.name,
            "extension": p.suffix.lower(),
            "size_bytes": p.stat().st_size,
            "modality": _modality(rel),
            "field": _field(rel),
        }
        if p.suffix.lower() in (".tif", ".tiff", ".npy", ".npz", ".png", ".webp", ".csv", ".jpg"):
            row.update(_inspect_array_file(p))
            sc = _sidecar_for(p)
            row["sidecar"] = sc.relative_to(raw_root).as_posix() if sc else None
            if sc is not None:
                try:
                    meta = load_json(sc)
                    row["channel_name"] = name_from_sidecar(meta)
                    row["units"] = units_from_sidecar(meta)
                    row["region_is_correlated_flag"] = region_correlated_flag(meta)
                    shp = row.get("shape")
                    if shp and len(shp) >= 2:
                        g = geometry_from_sidecar(meta, (shp[0], shp[1]))
                        if g is not None:
                            row.update(x_start_um=g.x_start, x_end_um=g.x_end, y_start_um=g.y_start,
                                       y_end_um=g.y_end, width_um=g.width_um, height_um=g.height_um,
                                       pixel_x_um=g.pixel_x_um, pixel_y_um=g.pixel_y_um,
                                       rotation_deg=g.rotation_deg, geometry_source=g.source)
                except Exception as e:
                    row["sidecar_error"] = f"{type(e).__name__}: {e}"
        elif p.suffix.lower() == ".json":
            try:
                meta = load_json(p)
                row["json_top_level_keys"] = list(meta.keys())[:30] if isinstance(meta, dict) else None
            except Exception as e:
                row["read_error"] = f"{type(e).__name__}: {e}"
        rows.append(row)
    return rows


def write_inventory(raw_root: Path, out_dir: Path) -> pd.DataFrame:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = build_inventory(raw_root)
    with open(out_dir / "dataset_inventory.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=1, default=str)
    df = pd.DataFrame(rows)
    flat = df.copy()
    for c in flat.columns:
        if flat[c].map(lambda v: isinstance(v, (list, dict))).any():
            flat[c] = flat[c].map(lambda v: json.dumps(v) if isinstance(v, (list, dict)) else v)
    flat.to_csv(out_dir / "dataset_inventory.csv", index=False)
    return df
