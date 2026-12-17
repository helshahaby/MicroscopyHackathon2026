"""Dataset catalog for the Zenodo record 24306933 ("SICM images dataset", LBNI-IBI-EPFL).

What the record actually contains (verified by inspecting every file, see reports/DATASET.md):

* 391 PNG, 200x300 uint16  - Gwyddion 16-bit exports, named ``YYYY-MM-DD_HH-MM-SS__NNNN*.gwy16bit.png``.
  These are four live-cell time-lapse sequences (frames ~8 min apart, gaps > 40 min separate sequences).
* 126 TIFF, 200x300 uint16 - ``NNN.gwy.tiff`` and ``NNN.gwy (2).tiff``: two different numbered series.
* 27 TIFF, 256x256 uint16  - ``NN.gwy.tiff``: one numbered series.
* 46 TIFF, 256x256x3 uint8 - 2022 sessions; the three channels are identical (greyscale stored as RGB).

All of it is SICM (scanning ion-conductance microscopy, a scanning-probe technique) topography.
There is no STEM image in the record; STEM support in this project is demonstrated on clearly
labelled synthetic lattices only (``gapsense.data.synthetic_stem``).

Splits are made by *sequence/session*, never by frame or patch: consecutive frames correlate at
r ~ 0.99, so a frame-level split would leak.
"""
from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

IMG_EXTS = (".png", ".tif", ".tiff")
_TS = re.compile(r"^(\d{4}-\d\d-\d\d)_(\d\d-\d\d-\d\d)__(\d+)")
_NUM = re.compile(r"^(\d+)\.gwy( \(2\))?\.tiff?$")

# Sequence -> split. Chosen so that test contains (a) a full unseen time-lapse sequence for
# temporal experiments, (b) a different image size (256x256 series) and (c) a different
# acquisition period (late-April 2022 sessions): generalisation to unseen data.
SPLITS = {
    "png_2020-06-09": "train",   # 270 frames
    "png_2020-06-16": "train",   # 57 frames
    "num200_a": "train",         # NNN.gwy.tiff
    "rgb_2022-01-25": "train", "rgb_2022-02-18": "train", "rgb_2022-03-11": "train",
    "rgb_2022-04-12": "train", "rgb_2022-04-13": "train", "rgb_2022-04-14": "train",
    "png_2020-06-05": "val",     # 21 frames
    "rgb_2022-04-19": "val",
    "png_2020-06-04": "test",    # 43 frames, unseen time-lapse
    "num200_b": "test",          # NNN.gwy (2).tiff
    "num256": "test",            # 256x256 series
    "rgb_2022-04-20": "test", "rgb_2022-04-22": "test",
    "rgb_2022-04-25": "test", "rgb_2022-04-26": "test",
}


def default_image_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "raw" / "Images"


def load_raw(path) -> np.ndarray:
    """Load exactly as stored (original dtype and values)."""
    p = Path(path)
    if p.suffix.lower() in (".tif", ".tiff"):
        import tifffile
        return tifffile.imread(p)
    from PIL import Image
    return np.asarray(Image.open(p))


def to_2d(a: np.ndarray) -> np.ndarray:
    """Greyscale-as-RGB -> single channel (channels are verified identical in the catalog)."""
    if a.ndim == 3 and a.shape[-1] in (3, 4):
        return a[..., 0]
    return a


@dataclass
class Normaliser:
    """Per-image min-max to [0,1]; keeps lo/hi so metrics are computed on the original scale."""
    lo: float
    hi: float

    @classmethod
    def fit(cls, a, mask_observed=None):
        v = a[mask_observed] if mask_observed is not None and mask_observed.any() else a
        lo, hi = float(np.min(v)), float(np.max(v))
        return cls(lo, hi if hi > lo else lo + 1.0)

    def fwd(self, a):
        return (np.asarray(a, np.float32) - self.lo) / (self.hi - self.lo)

    def inv(self, a):
        return np.asarray(a, np.float64) * (self.hi - self.lo) + self.lo

    def inv_scale(self, s):
        return np.asarray(s, np.float64) * (self.hi - self.lo)


def build_catalog(image_dir=None) -> pd.DataFrame:
    image_dir = Path(image_dir or default_image_dir())
    rows = []
    for p in sorted(image_dir.iterdir()):
        if p.suffix.lower() not in IMG_EXTS:
            continue
        a = load_raw(p)
        rgb_identical = None
        if a.ndim == 3:
            rgb_identical = bool(np.array_equal(a[..., 0], a[..., 1]) and np.array_equal(a[..., 0], a[..., 2]))
        a2 = to_2d(a)
        m, n = _TS.match(p.name), _NUM.match(p.name)
        ts, num = None, None
        if m:
            ts = _dt.datetime.strptime(m.group(1) + "_" + m.group(2), "%Y-%m-%d_%H-%M-%S")
            num = int(m.group(3))
            group = "png" if p.suffix.lower() == ".png" else "rgb"
        elif n:
            num = int(n.group(1))
            group = "num256" if a2.shape == (256, 256) else ("num200_b" if n.group(2) else "num200_a")
        else:
            group = "other"
        rows.append(dict(file=p.name, path=str(p), group=group, timestamp=ts, number=num,
                         height=a2.shape[0], width=a2.shape[1], dtype=str(a.dtype),
                         stored_shape="x".join(map(str, a.shape)), rgb_identical=rgb_identical,
                         vmin=float(a2.min()), vmax=float(a2.max()), modality="SICM"))
    df = pd.DataFrame(rows)

    # sequences
    seq = []
    for _, r in df.iterrows():
        if r.group in ("num200_a", "num200_b", "num256"):
            seq.append(r.group)
        elif r.group == "rgb":
            seq.append(f"rgb_{r.timestamp:%Y-%m-%d}")
        else:
            seq.append(None)
    df["sequence"] = seq
    png = df[df.group == "png"].sort_values("timestamp")
    start, prev = None, None
    for i, r in png.iterrows():
        if prev is None or (r.timestamp - prev).total_seconds() > 40 * 60:
            start = r.timestamp
        df.loc[i, "sequence"] = f"png_{start:%Y-%m-%d}"
        prev = r.timestamp
    # frame order inside a sequence
    df["frame"] = -1
    for s, g in df.groupby("sequence"):
        key = g.timestamp if g.timestamp.notna().all() else g.number
        order = key.sort_values(kind="stable").index
        df.loc[order, "frame"] = np.arange(len(order))
    df["temporal"] = df.group == "png"          # verified ~8-min-spaced live-cell time-lapse
    df["split"] = df.sequence.map(SPLITS).fillna("unassigned")
    return df.sort_values(["split", "sequence", "frame"]).reset_index(drop=True)


def leakage_report(df: pd.DataFrame, size=48, threshold=0.95) -> pd.DataFrame:
    """Max normalised cross-correlation (down-sampled) between images of different splits.
    Any pair above `threshold` would indicate a near-duplicate crossing the split boundary."""
    from skimage.transform import resize
    vecs = []
    for p in df.path:
        a = resize(to_2d(load_raw(p)).astype(np.float64), (size, size), anti_aliasing=True)
        a = (a - a.mean()) / (a.std() + 1e-9)
        vecs.append(a.ravel() / size)
    V = np.array(vecs)
    C = V @ V.T
    out = []
    splits = df.split.values
    for s1 in ("train", "val", "test"):
        for s2 in ("train", "val", "test"):
            if s1 >= s2:
                continue
            i, j = np.where(splits == s1)[0], np.where(splits == s2)[0]
            sub = C[np.ix_(i, j)]
            k = np.unravel_index(np.argmax(sub), sub.shape)
            out.append(dict(split_a=s1, split_b=s2, max_corr=float(sub.max()),
                            n_pairs_above=int((sub > threshold).sum()),
                            file_a=df.file.iloc[i[k[0]]], file_b=df.file.iloc[j[k[1]]]))
    return pd.DataFrame(out)


def load_catalog(path=None) -> pd.DataFrame:
    path = Path(path or Path(__file__).resolve().parents[3] / "data" / "catalog.csv")
    df = pd.read_csv(path, parse_dates=["timestamp"])
    root = Path(__file__).resolve().parents[3]
    df["path"] = [str(root / "data" / "raw" / "Images" / f) for f in df.file]   # relocatable
    return df


def load_image(row_or_path) -> np.ndarray:
    """2-D float64 image on its ORIGINAL intensity scale."""
    p = row_or_path.path if hasattr(row_or_path, "path") else row_or_path
    return to_2d(load_raw(p)).astype(np.float64)
