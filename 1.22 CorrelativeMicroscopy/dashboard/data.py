"""Cached access to saved analysis outputs (the dashboard never fabricates data: missing outputs are shown as missing)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
sys.path.insert(0, str(ROOT))

MATERIALS = {"brass": "Cu–Zn brass", "polymer": "PS/LDPE polymer", "superconducting_wire": "Nb₃Sn superconducting wire"}
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
SEQ = [[0, "#f3f7fd"], [0.35, "#9cc4f2"], [0.7, "#257de0"], [1, "#0f3f7a"]]
DIV = [[0, "#1c5cab"], [0.25, "#8fb8ea"], [0.5, "#d9d9d9"], [0.75, "#f5a77d"], [1, "#b84a12"]]


def available() -> list[str]:
    return [m for m in MATERIALS if (OUT / m / "summary.json").exists()]


@st.cache_data(show_spinner=False)
def jload(material: str, name: str):
    p = OUT / material / name
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


@st.cache_data(show_spinner=False)
def csv(material: str, name: str):
    p = OUT / material / name
    return pd.read_csv(p) if p.exists() else None


@st.cache_resource(show_spinner=False)
def _npz(material: str):
    p = OUT / material / "arrays.npz"
    return np.load(p) if p.exists() else None


@st.cache_data(show_spinner=False, max_entries=64)
def arr(material: str, key: str):
    z = _npz(material)
    if z is None or key not in z.files:
        return None
    return np.asarray(z[key])


def keys(material: str, prefix: str) -> list[str]:
    z = _npz(material)
    return [] if z is None else [k[len(prefix):] for k in z.files if k.startswith(prefix)]


def extent(material: str, field: str):
    g = arr(material, f"{field}__geometry")
    return None if g is None else (float(g[0]), float(g[1]), float(g[2]), float(g[3]))


def select_material(label="Dataset", key="mat") -> str | None:
    av = available()
    if not av:
        st.error("No analysis outputs found. Run `python run.py --all` first (see README).")
        return None
    default = st.session_state.get("material", av[0])
    m = st.sidebar.selectbox(label, av, index=av.index(default) if default in av else 0,
                             format_func=lambda x: MATERIALS[x], key=key)
    st.session_state["material"] = m
    return m


def downsample(img, max_px: int = 400) -> np.ndarray:
    """NaN-aware block-mean downsampling to ≤ max_px per side, float32 (keeps browser payloads small)."""
    a = np.asarray(img, np.float32)
    f = int(np.ceil(max(a.shape) / max_px))
    if f <= 1:
        return a
    H, W = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    b = a[:H, :W].reshape(H // f, f, W // f, f)
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(b, axis=(1, 3)).astype(np.float32)


def contour_lines(img, level, ext, max_points: int = 20000, smooth_px: float = 1.5, min_len: int = 12):
    """Iso-contour computed on the server (skimage) → (x, y) lists with None separators for one Scatter trace.

    Avoids plotly.js client-side contouring of large grids (which froze the browser).  The map is lightly smoothed
    (display only), NaN regions are filled with the median so the data border is not contoured, fragments shorter
    than ``min_len`` points are dropped, and the longest contours are kept within the point budget."""
    from scipy import ndimage as ndi
    from skimage import measure
    a = np.asarray(img, float)
    fin = np.isfinite(a)
    if not fin.any():
        return [], []
    filled = np.where(fin, a, np.nanmedian(a))
    if smooth_px > 0:
        filled = ndi.gaussian_filter(filled, smooth_px)
    H, W = a.shape
    sx = (ext[1] - ext[0]) / max(W - 1, 1)
    sy = (ext[3] - ext[2]) / max(H - 1, 1)
    segs = sorted((c for c in measure.find_contours(filled, level) if len(c) >= min_len), key=len, reverse=True)
    xs, ys, used = [], [], 0
    for c in segs:
        if used + len(c) > max_points:
            break
        inside = fin[np.clip(c[:, 0].round().astype(int), 0, H - 1), np.clip(c[:, 1].round().astype(int), 0, W - 1)]
        c = c[inside]                       # never draw contours through no-data regions
        if len(c) < 2:
            continue
        xs += list(ext[0] + c[:, 1] * sx) + [None]
        ys += list(ext[2] + c[:, 0] * sy) + [None]
        used += len(c)
    return xs, ys


def heat(img, ext=None, cmap="gray", sym=False, title=None, stride=None, height=420, pct=(1, 99), colorbar_title="",
         categorical=False):
    """Plotly heatmap of an image (downsampled for responsiveness), stage-µm axes, y downwards.
    Categorical maps use nearest-neighbour subsampling (never averaging class labels)."""
    import plotly.graph_objects as go
    a = np.asarray(img, np.float32)
    if categorical and not stride:
        stride = max(1, int(np.ceil(max(a.shape) / 400)))
    a = a[::stride, ::stride] if stride else downsample(a, 400)
    fin = np.isfinite(a)
    lo, hi = (np.percentile(a[fin], pct) if fin.any() else (0, 1))
    if sym:
        m = max(abs(lo), abs(hi))
        lo, hi = -m, m
    # named maps are looked up; custom colour scales (lists) are passed through unchanged
    cs = {"gray": "gray", "seq": SEQ, "div": DIV}.get(cmap, cmap) if isinstance(cmap, str) else cmap
    kw = {}
    if ext:
        kw = dict(x=np.linspace(ext[0], ext[1], a.shape[1]), y=np.linspace(ext[2], ext[3], a.shape[0]))
    fig = go.Figure(go.Heatmap(z=a, zmin=lo, zmax=hi, colorscale=cs, colorbar=dict(title=colorbar_title, thickness=10),
                               hovertemplate="x %{x:.2f} µm<br>y %{y:.2f} µm<br>value %{z:.4g}<extra></extra>", **kw))
    fig.update_yaxes(autorange="reversed", scaleanchor="x", title="y (µm)")
    fig.update_xaxes(title="x (µm)")
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30 if title else 10, b=10), title=title,
                      plot_bgcolor="white")
    return fig


def fmt(v, nd=3):
    try:
        v = float(v)
        return "n/a" if not np.isfinite(v) else f"{v:.{nd}g}"
    except (TypeError, ValueError):
        return "n/a"
