"""CNT Vision engine: find tubes in a frame at any magnification and measure their outer diameters (nm).

Pipeline (physical units through the frame's calibrated pixel size `dx`):
  1. flat-field normalization; robust noise estimate;
  2. CANDIDATES: dark-ridge centrelines at scales 0.45-12 nm (Hessian), straight chunks by probabilistic Hough
     (a curved tube becomes several chunks; at a crossing each chunk follows one direction);
  3. PHYSICS FIT per chunk: perpendicular profiles every pixel, aligned by FFT cross-correlation and averaged; the
     projected-annulus model (`diameter.profile_model`) gives outer/inner radius, blur, Fresnel term, SNR, R^2;
  4. FEATURES per chunk: fit parameters, hole-edge statistics (texture/brightness asymmetry across the line),
     context (a wider parallel tube covering it, parallel neighbours, wall-pair partner);
  5. LEARNED ACCEPTANCE + CALIBRATION (`ChunkModel`, trained on TRAINING samples' frames against truth,
     sample-grouped CV): P(chunk is a real tube measured within tolerance) and the calibrated diameter;
  6. wall-pair merge (two parallel bands with a lumen re-fitted as one tube), suppression of anything inside an
     accepted wider tube, linking of chunks into tubes, flags (`bundle_suspect`, `ambiguous`, `short`) and a
     confidence in [0, 1].
Without a trained model, conservative hand rules stand in for step 5.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from cnt_autopilot.diameter.profile_model import ProfileFit, fit_profile
from cnt_autopilot.vision.common import Segment, align_profiles, noise_level, normalize, ridge_segments, sample_profiles

WALL_NM = 0.34
MODEL_PATH = Path(__file__).resolve().parents[3] / "models" / "chunk_model.pkl"


@dataclass
class Chunk:
    seg: Segment
    fit: ProfileFit
    d_nm: float  # raw outer diameter 2 r_o (nm)
    inner_nm: float
    length_nm: float
    centre: np.ndarray  # px (row, col): fitted axis midpoint
    n_prof: int
    scale_nm: float
    dx_nm: float
    edge_tex: float = 1.0
    edge_step: float = 0.0
    noise: float = 0.0
    feats: dict = field(default_factory=dict)
    p_good: float = 1.0
    d_cal: float = 0.0
    merged: bool = False

    @property
    def t(self) -> np.ndarray:
        return self.seg.direction

    def ends(self) -> tuple[np.ndarray, np.ndarray]:
        h = self.seg.length / 2
        return self.centre - self.t * h, self.centre + self.t * h


@dataclass
class TubeMeasurement:
    d_raw_nm: float  # length-weighted median of raw chunk diameters (nm)
    d_nm: float  # calibrated outer diameter (nm)
    sd_nm: float  # measurement sd (nm)
    inner_nm: float
    length_nm: float  # visible length in this frame
    confidence: float
    flags: list[str]
    chunks: list[Chunk] = field(repr=False)
    p0: np.ndarray = field(default_factory=lambda: np.zeros(2))  # px (row, col) ends of the visible axis
    p1: np.ndarray = field(default_factory=lambda: np.zeros(2))
    spread_nm: float = 0.0
    snr: float = 0.0

    @property
    def angle(self) -> float:
        v = self.p1 - self.p0
        return float(np.arctan2(v[0], v[1]))


@dataclass
class MeasureConfig:
    scales_nm: tuple[float, ...] = (12.0, 6.0, 3.0, 1.5, 0.8, 0.45)
    min_len_nm: float = 8.0
    min_len_px: float = 12.0
    z_thresh: float = 4.5
    max_segments_per_scale: int = 15
    max_wall_pairs: int = 6
    min_snr: float = 4.0
    min_r2: float = 0.3
    max_d_nm: float = 40.0
    p_accept: float = 0.5


FEATURES = ["dx_nm", "scale_nm", "d_nm", "inner_nm", "inner_frac", "blur_nm", "r2", "log_chi2", "log_snr", "A_n", "B_n",
            "length_nm", "n_prof", "c_nm", "edge_tex", "edge_step", "covered", "n_par", "par_gap_nm", "d_over_scale",
            "d_px", "merged"]


def _perp(p: np.ndarray, a: np.ndarray, t: np.ndarray) -> tuple[float, float]:
    v = p - a
    return float(abs(v[0] * t[1] - v[1] * t[0])), float(v @ t)


class _Frame:
    """Per-frame working images."""

    def __init__(self, image: np.ndarray, dx_m: float):
        self.dx_nm = dx_m * 1e9
        im = np.asarray(image, np.float64)
        self.rel = normalize(im, flat_sigma_px=max(30.0 / self.dx_nm, 32.0))
        self.level = ndi.gaussian_filter(im, 2.0)
        self.noise_px = noise_level(self.rel)
        self.rel_s = ndi.gaussian_filter(self.rel, max(0.08 / self.dx_nm, 0.5))


def _fit_chunk(fr: _Frame, seg: Segment, r0_px: float, hw_px: float, scale_nm: float) -> Chunk | None:
    dx_nm = fr.dx_nm
    du = float(np.clip(r0_px / 10, 0.5, 2.0))
    u, s, prof = sample_profiles(fr.rel, seg, hw_px, step_px=1.0, du_px=du, trim_px=1.0)
    ok_rows = np.isfinite(prof).all(1)
    if ok_rows.sum() < 6:
        return None
    prof = prof[ok_rows]
    mean, shifts = align_profiles(u, prof, max_shift_px=max(1.0, 0.25 * r0_px))
    noise = fr.noise_px / np.sqrt(len(prof)) * 1.5
    fit = fit_profile(u, mean, r0=r0_px, noise=noise, wall=WALL_NM / dx_nm, s0=max(0.6, 0.1 * r0_px), c_max=max(0.5 * r0_px, 1.5 / dx_nm))
    if not np.isfinite(fit.r_o):
        return None
    off = fit.c + float(np.mean(shifts)) * (u[1] - u[0])
    centre = seg.mid + off * seg.normal
    ch = Chunk(seg, fit, 2 * fit.r_o * dx_nm, 2 * fit.r_i * dx_nm, seg.length * dx_nm, centre, int(len(prof)), scale_nm, dx_nm, noise=noise)
    ch.edge_tex, ch.edge_step = _edge_stats(fr, ch)
    return ch


def _edge_stats(fr: _Frame, ch: Chunk) -> tuple[float, float]:
    """Texture ratio and brightness step between bands 2-10 nm outside either side of the tube: a hole edge has
    textured film on one side and smooth vacuum on the other; a tube has the same background on both sides."""
    dx_nm = fr.dx_nm
    r = ch.d_nm / 2 / dx_nm
    seg = Segment(*ch.ends(), ch.seg.scale_px, 0.0)
    hw = r + 10.0 / dx_nm
    u, _, prof = sample_profiles(fr.rel, seg, hw, step_px=2.0, du_px=1.0)
    _, _, lvl = sample_profiles(fr.level, seg, hw, step_px=2.0, du_px=1.0)
    lo, hi = r + 2.0 / dx_nm, r + 10.0 / dx_nm
    L, R = (u < -lo) & (u > -hi), (u > lo) & (u < hi)
    if L.sum() < 3 or R.sum() < 3:
        return 1.0, 0.0
    hp = prof - ndi.uniform_filter1d(np.nan_to_num(prof, nan=1.0), size=max(3, int(1.0 / dx_nm)), axis=1)
    sl, sr = np.nanstd(hp[:, L]), np.nanstd(hp[:, R])
    tex = float(max(sl, sr) / max(min(sl, sr), 1e-9))
    step = float(abs(np.nanmean(lvl[:, L]) - np.nanmean(lvl[:, R])) / max(np.nanmean(lvl), 1e-9))
    return tex, step


def candidate_chunks(image: np.ndarray, dx_m: float, cfg: MeasureConfig | None = None) -> tuple[list[Chunk], _Frame]:
    """High-recall candidates with physics fits and features (no learned decisions yet)."""
    cfg = cfg or MeasureConfig()
    fr = _Frame(image, dx_m)
    dx_nm = fr.dx_nm
    out: list[Chunk] = []
    for sc in cfg.scales_nm:
        sig = sc / dx_nm
        if sig < 0.8 or sig > 40:
            continue
        segs = ridge_segments(fr.rel_s, sig, min_len_px=max(cfg.min_len_nm / dx_nm, 3 * sig, cfg.min_len_px), z_thresh=cfg.z_thresh,
                              max_gap_px=max(2.0, sig))
        segs.sort(key=lambda g: -g.strength * g.length)
        for g in segs[: cfg.max_segments_per_scale]:
            if any(_same(g.mid, g.direction, c, dx_nm) for c in out):
                continue
            ch = _fit_chunk(fr, g, r0_px=1.2 * sig, hw_px=max(4.0 * sig, 3.0 / dx_nm) + 2.0 / dx_nm, scale_nm=sc)
            if ch is None or ch.fit.snr < cfg.min_snr or ch.fit.r2 < cfg.min_r2 or ch.d_nm > cfg.max_d_nm:
                continue
            out.append(ch)
    out += _wall_pair_candidates(fr, out, cfg)
    _context_features(out, dx_nm)
    return out, fr


def _same(p, t, c: Chunk, dx_nm: float) -> bool:
    """A new ridge segment re-detects an already fitted chunk (same axis within 1/3 radius, overlapping)."""
    if abs(t @ c.t) < 0.97:
        return False
    dist, s = _perp(p, c.ends()[0], c.t)
    return dist < max(0.35 * c.d_nm / dx_nm, 1.5) and 0 < s < c.seg.length


def _wall_pair_candidates(fr: _Frame, chunks: list[Chunk], cfg: MeasureConfig) -> list[Chunk]:
    """Parallel dark bands separated by a lumen (a multi-walled tube whose two wall bands were found separately):
    fit the enclosing tube as an extra candidate. Only band pairs of similar width (< 6 nm each, ratio < 1.8),
    strongest first, at most `max_wall_pairs`, and not already covered by a fitted chunk of that size."""
    dx_nm = fr.dx_nm
    pairs = []
    for i in range(len(chunks)):
        for j in range(i + 1, len(chunks)):
            a, b = chunks[i], chunks[j]
            if abs(a.t @ b.t) < 0.97 or max(a.d_nm, b.d_nm) > 6.0 or max(a.d_nm, b.d_nm) > 1.8 * min(a.d_nm, b.d_nm):
                continue
            dist, s = _perp(b.centre, a.ends()[0], a.t)
            gap_nm = dist * dx_nm - (a.d_nm + b.d_nm) / 2
            if not (0.6 < gap_nm < 30) or not (-0.5 * b.seg.length < s < a.seg.length + 0.5 * b.seg.length):
                continue
            pairs.append((a.fit.snr + b.fit.snr, a, b, dist))
    pairs.sort(key=lambda p: -p[0])
    extra: list[Chunk] = []
    for _, a, b, dist in pairs:
        if len(extra) >= cfg.max_wall_pairs:
            break
        mid = 0.5 * (a.centre + b.centre)
        r_out = (dist + 0.5 * (a.d_nm + b.d_nm) / dx_nm) / 2
        if any(abs(c.t @ a.t) > 0.97 and _perp(mid, c.ends()[0], c.t)[0] < 0.25 * r_out and c.d_nm > 1.4 * r_out * dx_nm for c in chunks + extra):
            continue
        L = min(a.seg.length, b.seg.length)
        seg = Segment(mid - a.t * L / 2, mid + a.t * L / 2, a.seg.scale_px, 0.0)
        big = _fit_chunk(fr, seg, r0_px=r_out, hw_px=r_out + 4.0 / dx_nm, scale_nm=2 * r_out * dx_nm)
        if big is None or big.fit.snr < cfg.min_snr or big.fit.r2 < cfg.min_r2:
            continue
        big.merged = True
        extra.append(big)
    return extra


def _context_features(chunks: list[Chunk], dx_nm: float) -> None:
    for c in chunks:
        covered, n_par, gap_min = 0.0, 0, 99.0
        for o in chunks:
            if o is c or abs(c.t @ o.t) < 0.94:
                continue
            dist, s = _perp(c.centre, o.ends()[0], o.t)
            if not (-0.5 * c.seg.length < s < o.seg.length + 0.5 * c.seg.length):
                continue
            if o.d_nm > 1.15 * c.d_nm and dist < (o.d_nm / 2 + 0.3) / dx_nm:
                covered = max(covered, o.d_nm / c.d_nm)
            gap = dist * dx_nm - (o.d_nm + c.d_nm) / 2
            if gap < 3.0 and dist > 0.3 * c.d_nm / dx_nm:
                n_par += 1
                gap_min = min(gap_min, gap)
        f = c.fit
        c.feats = {"dx_nm": dx_nm, "scale_nm": c.scale_nm, "d_nm": c.d_nm, "inner_nm": c.inner_nm,
                   "inner_frac": c.inner_nm / max(c.d_nm, 1e-9), "blur_nm": f.s * dx_nm, "r2": f.r2,
                   "log_chi2": float(np.log10(max(f.chi2, 1e-6))), "log_snr": float(np.log10(max(f.snr, 1e-6))),
                   "A_n": f.A / max(c.noise, 1e-9) / 100.0, "B_n": f.B / max(c.noise, 1e-9) / 100.0, "length_nm": c.length_nm,
                   "n_prof": c.n_prof, "c_nm": abs(f.c) * dx_nm, "edge_tex": c.edge_tex, "edge_step": c.edge_step,
                   "covered": covered, "n_par": n_par, "par_gap_nm": gap_min, "d_over_scale": c.d_nm / c.scale_nm,
                   "d_px": c.d_nm / dx_nm, "merged": float(c.merged)}


# ------------------------------------------------------------------------------------------------ learned layer
class ChunkModel:
    """Acceptance classifier + diameter calibration (log-ratio regression) + residual-sd model, trained offline on
    training-sample frames (see experiments/train_vision.py)."""

    def __init__(self, clf, reg, sd_reg, features: list[str], info: dict):
        self.clf, self.reg, self.sd_reg, self.features, self.info = clf, reg, sd_reg, features, info

    def X(self, chunks: list[Chunk]) -> np.ndarray:
        return np.array([[c.feats[k] for k in self.features] for c in chunks], float)

    def apply(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        X = self.X(chunks)
        p = self.clf.predict_proba(X)[:, 1]
        lr = self.reg.predict(X)
        sd = np.exp(self.sd_reg.predict(X))
        for c, pi, li, si in zip(chunks, p, lr, sd):
            c.p_good = float(pi)
            c.d_cal = float(max(c.d_nm * np.exp(li), 0.4))
            c.feats["sd_log"] = float(si)

    def save(self, path: Path = MODEL_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: Path = MODEL_PATH) -> "ChunkModel | None":
        if not Path(path).exists():
            return None
        with open(path, "rb") as fh:
            return pickle.load(fh)


_MODEL_CACHE: dict[str, ChunkModel | None] = {}


def default_model() -> ChunkModel | None:
    if "m" not in _MODEL_CACHE:
        _MODEL_CACHE["m"] = ChunkModel.load()
    return _MODEL_CACHE["m"]


def _rule_based(chunks: list[Chunk]) -> None:
    for c in chunks:
        good = c.fit.snr > 6 and c.fit.r2 > 0.5 and c.edge_tex < 1.6 and c.edge_step < 0.12 and c.feats["covered"] == 0
        c.p_good = 0.9 if good else 0.1
        c.d_cal = max(c.d_nm - WALL_NM, 0.4)  # the simulated tube solid extends GAP/2 beyond the wall atoms each side
        c.feats["sd_log"] = 0.1


def measure_frame(image: np.ndarray, dx_m: float, cfg: MeasureConfig | None = None, model: ChunkModel | None | str = "default") -> list[TubeMeasurement]:
    cfg = cfg or MeasureConfig()
    chunks, fr = candidate_chunks(image, dx_m, cfg)
    m = default_model() if model == "default" else model
    if m is not None:
        m.apply(chunks)
    else:
        _rule_based(chunks)
    keep = [c for c in chunks if c.p_good >= cfg.p_accept]
    keep = _suppress(keep, fr.dx_nm)
    return _link(keep, fr.dx_nm)


def _suppress(chunks: list[Chunk], dx_nm: float) -> list[Chunk]:
    """Greedy by acceptance x size: drop chunks inside an already kept wider tube or re-detecting a kept one."""
    chunks = sorted(chunks, key=lambda c: -(c.p_good * (1 + 0.1 * c.d_cal)))
    keep: list[Chunk] = []
    for c in chunks:
        drop = False
        for k in keep:
            if abs(c.t @ k.t) < 0.94:
                continue
            dist, s = _perp(c.centre, k.ends()[0], k.t)
            if not (-0.5 * c.seg.length < s < k.seg.length + 0.5 * c.seg.length):
                continue
            if dist < (k.d_cal / 2 + 0.2) / dx_nm and k.d_cal > 1.15 * c.d_cal:
                drop = True  # inside a wider tube
            elif dist < 0.5 * max(k.d_cal, c.d_cal) / dx_nm:
                drop = True  # same tube
            if drop:
                break
        if not drop:
            keep.append(c)
    return keep


def _link(chunks: list[Chunk], dx_nm: float) -> list[TubeMeasurement]:
    """Union chunks that continue each other (curved tubes, broken detections) into tubes."""
    n = len(chunks)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    ends = [c.ends() for c in chunks]
    for i in range(n):
        for j in range(i + 1, n):
            a, b = chunks[i], chunks[j]
            if abs(a.d_cal - b.d_cal) > 0.2 * max(a.d_cal, b.d_cal) + 0.3 or abs(a.t @ b.t) < 0.8:
                continue
            gap = min(np.hypot(*(p - q)) for p in ends[i] for q in ends[j]) * dx_nm
            if gap < max(4.0, a.d_cal):
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    tubes = []
    for idx in groups.values():
        cs = [chunks[i] for i in idx]
        L = np.array([c.length_nm for c in cs])
        w = L * np.array([c.p_good for c in cs])
        d = np.array([c.d_cal for c in cs])
        o = np.argsort(d)
        cw = np.cumsum(w[o]) / w.sum()
        dmed = float(d[o][min(np.searchsorted(cw, 0.5), len(d) - 1)])
        draw = float(np.median([c.d_nm for c in cs]))
        spread = float(np.sqrt(np.average((d - dmed) ** 2, weights=w))) if len(cs) > 1 else 0.0
        sd_log = float(np.sqrt(1.0 / np.sum(1.0 / np.square([c.feats.get("sd_log", 0.1) for c in cs]))))
        pts = np.concatenate([np.stack(ends[i]) for i in idx])
        t = cs[int(np.argmax(L))].t
        proj = pts @ t
        p0, p1 = pts[np.argmin(proj)], pts[np.argmax(proj)]
        snr = float(np.sqrt(np.sum([c.fit.snr ** 2 for c in cs])))
        p_good = float(np.average([c.p_good for c in cs], weights=L))
        inner = float(np.median([c.inner_nm for c in cs]))
        tm = TubeMeasurement(draw, dmed, max(sd_log * dmed, spread), inner, float(L.sum()), p_good, [], cs, p0, p1, spread, snr)
        tubes.append(tm)
    _flag(tubes, dx_nm)
    return tubes


def _flag(tubes: list[TubeMeasurement], dx_nm: float) -> None:
    for i, t in enumerate(tubes):
        flags = []
        tdir = (t.p1 - t.p0) / max(np.hypot(*(t.p1 - t.p0)), 1e-9)
        mid = 0.5 * (t.p0 + t.p1)
        for j, o in enumerate(tubes):
            if i == j:
                continue
            odir = (o.p1 - o.p0) / max(np.hypot(*(o.p1 - o.p0)), 1e-9)
            if abs(tdir @ odir) < 0.95:
                continue
            dist, s = _perp(mid, o.p0, odir)
            gap = dist * dx_nm - (t.d_nm + o.d_nm) / 2
            if gap < 1.0 and -5 / dx_nm < s < np.hypot(*(o.p1 - o.p0)) + 5 / dx_nm:
                flags.append("bundle_suspect")
                break
        if t.spread_nm > 0.12 * t.d_nm + 0.2:
            flags.append("ambiguous")
        if t.length_nm < 12:
            flags.append("short")
        conf = t.confidence * (0.7 if "bundle_suspect" in flags else 1.0) * (0.6 if "ambiguous" in flags else 1.0) * min(1.0, t.length_nm / 15)
        t.flags, t.confidence = flags, float(np.clip(conf, 0, 1))
