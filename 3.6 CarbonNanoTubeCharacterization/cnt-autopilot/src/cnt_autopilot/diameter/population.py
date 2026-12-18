"""The measured tube population: unique tubes in specimen (stage) coordinates, deduplicated across frames.

A tube seen in a survey frame and again in a zoom frame (or in overlapping frames) is ONE tube: its axis segments
coincide in stage coordinates. Each unique tube keeps its most precise measurement (smallest sd); duplicates only
improve precision, they never add population mass. Inverse-probability weights (1 / detection probability at the
imaging setting that FIRST detected it, from the training-set recall curves) correct the diameter-dependent
detection bias; confidence scales the weight down for flagged/ambiguous observations.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from cnt_autopilot.diameter.calibration import meas_sd, min_d_evidence
from cnt_autopilot.simulator.controller import Observation
from cnt_autopilot.vision.measure import TubeMeasurement


@dataclass
class TubeRecord:
    uid: int
    d_nm: float
    sd_nm: float
    confidence: float
    flags: list[str]
    a: np.ndarray  # stage coords (m) of the visible axis ends
    b: np.ndarray
    imaging: str  # setting of the best measurement
    first_imaging: str  # setting that first detected it (for the detection-bias weight)
    n_obs: int = 1
    history: list[tuple[str, float, float]] = field(default_factory=list)  # (imaging, d, sd)
    ipw: float = 1.0
    segs: list = field(default_factory=list)  # every observed axis piece (stage m): a curved tube is a chain

    evidence: bool = True  # False: a detection only (e.g. a thin survey tube, likely a bundle): a zoom candidate

    @property
    def weight(self) -> float:
        return self.confidence * self.ipw if self.evidence else 0.0

    @property
    def mid(self) -> np.ndarray:
        return 0.5 * (self.a + self.b)


def to_stage(obs: Observation, tm: TubeMeasurement) -> tuple[np.ndarray, np.ndarray]:
    xa, ya = obs.pixel_to_stage(tm.p0[0], tm.p0[1])
    xb, yb = obs.pixel_to_stage(tm.p1[0], tm.p1[1])
    return np.array([xa, ya], float), np.array([xb, yb], float)


MAX_GAP_M = 350e-9  # chosen on training sample S3 vs the oracle (experiments/validate_dedupe.py): 5/45 duplicates, 0 false merges
MAX_TURN_DEG = 60.0


def _d_compatible(d1: float, sd1: float, d2: float, sd2: float) -> bool:
    """Diameters consistent with one tube: within 3 combined measurement sds (coarse survey values of thin tubes are
    noisy) or a 15% + 0.4 nm floor."""
    return abs(d1 - d2) < max(0.15 * max(d1, d2) + 0.4, 3.0 * math.hypot(sd1, sd2))


def _seg_match(a, b, ra, rb, d_nm: float) -> float:
    """Distance-like score (< inf when piece a-b and piece ra-rb are the same tube): overlapping views of one
    stretch, or a continuation beyond a frame border."""
    t = (b - a) / max(np.hypot(*(b - a)), 1e-15)
    rt = (rb - ra) / max(np.hypot(*(rb - ra)), 1e-15)
    tol = max(0.6 * d_nm, 3.0) * 1e-9 + 15e-9  # stage/view play and drift: ~15 nm
    dist = math.inf
    if abs(t @ rt) >= 0.85:
        mid, rmid = 0.5 * (a + b), 0.5 * (ra + rb)
        dist = min(_seg_dist(mid, ra, rb), _seg_dist(rmid, a, b), _seg_dist(a, ra, rb), _seg_dist(b, ra, rb))
    if dist < tol:
        return dist
    c = _continuation(a, b, ra, rb)
    return tol * 0.99 + c * 1e-3 if c is not None else math.inf


def _continuation(a: np.ndarray, b: np.ndarray, ra: np.ndarray, rb: np.ndarray, max_gap: float | None = None,
                  max_turn_deg: float | None = None) -> float | None:
    """End-to-end gap (m) if segment a-b continues record ra-rb beyond one of its ends, as a curved tube does across a
    frame border (persistence length >= 500 nm: the heading turns slowly). The gap vector and the new segment must
    both run on from the record's end tangent within `max_turn_deg`; None otherwise."""
    max_gap = MAX_GAP_M if max_gap is None else max_gap
    cmax = math.cos(math.radians(MAX_TURN_DEG if max_turn_deg is None else max_turn_deg))
    best = None
    for q, q_in in ((ra, rb), (rb, ra)):  # record end q, its other end q_in
        t_out = (q - q_in) / max(np.hypot(*(q - q_in)), 1e-15)  # tangent pointing out of the record at q
        for p, p_far in ((a, b), (b, a)):  # new segment's near end p
            g = p - q
            gap = float(np.hypot(*g))
            if gap > max_gap:
                continue
            t_new = (p_far - p) / max(np.hypot(*(p_far - p)), 1e-15)  # new segment heading away from the record
            if t_new @ t_out < cmax:
                continue
            if gap > 10e-9 and (g / gap) @ t_out < cmax:
                continue
            best = gap if best is None else min(best, gap)
    return best


def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    v = b - a
    L2 = float(v @ v)
    s = 0.0 if L2 == 0 else float(np.clip((p - a) @ v / L2, 0, 1))
    return float(np.hypot(*(a + s * v - p)))


class Population:
    def __init__(self, detection=None):
        self.tubes: list[TubeRecord] = []
        self._next = 0
        self.detection = detection  # callable (d_nm, imaging) -> probability, or None

    def add_frame(self, obs: Observation, meas: list[TubeMeasurement], min_conf: float = 0.05) -> tuple[int, int]:
        """Merge a frame's tubes; returns (new unique tubes, re-observed tubes)."""
        new = seen = 0
        for tm in meas:
            if tm.confidence < min_conf:
                continue
            # calibrated noise of this imaging setting (held-out residuals), inflated for suspected bundle members
            tm.sd_nm = max(tm.sd_nm, meas_sd(tm.d_nm, obs.imaging) * (1.5 if "bundle_suspect" in tm.flags else 1.0))
            a, b = to_stage(obs, tm)
            rec = self._find(a, b, tm.d_nm, tm.sd_nm)
            if rec is None:
                rec = TubeRecord(self._next, tm.d_nm, tm.sd_nm, tm.confidence, list(tm.flags), a, b, obs.imaging, obs.imaging,
                                 history=[(obs.imaging, tm.d_nm, tm.sd_nm)])
                rec.segs.append((a, b))
                rec.ipw = self._ipw(tm.d_nm, obs.imaging)
                rec.evidence = self._is_evidence(tm.d_nm, obs.imaging)
                self._next += 1
                self.tubes.append(rec)
                new += 1
            else:
                rec.n_obs += 1
                rec.segs.append((a, b))
                rec.history.append((obs.imaging, tm.d_nm, tm.sd_nm))
                # extend the known axis
                pts = np.stack([rec.a, rec.b, a, b])
                t = (rec.b - rec.a) / max(np.hypot(*(rec.b - rec.a)), 1e-15)
                pr = pts @ t
                rec.a, rec.b = pts[np.argmin(pr)], pts[np.argmax(pr)]
                if tm.sd_nm < rec.sd_nm or (tm.confidence > 1.5 * rec.confidence):
                    rec.d_nm, rec.sd_nm, rec.confidence, rec.flags, rec.imaging = tm.d_nm, tm.sd_nm, max(tm.confidence, rec.confidence), list(tm.flags), obs.imaging
                    rec.evidence = self._is_evidence(tm.d_nm, obs.imaging)
                seen += 1
        new -= self._consolidate()
        return new, seen

    def _find(self, a: np.ndarray, b: np.ndarray, d_nm: float, sd_nm: float = 0.0) -> TubeRecord | None:
        best, bd = None, math.inf
        for r in self.tubes:
            if not _d_compatible(d_nm, sd_nm, r.d_nm, r.sd_nm):
                continue
            for ra, rb in (r.segs or [(r.a, r.b)]):
                dist = _seg_match(a, b, ra, rb, max(d_nm, r.d_nm))
                if dist < bd:
                    best, bd = r, dist
        return best

    def _consolidate(self) -> int:
        """Merge records that turn out to be one tube once their diameters are refined (e.g. two pieces of a long
        tube first seen at survey magnification with discordant coarse diameters, later both zoomed). Returns the
        number of merges."""
        merged = 0
        changed = True
        while changed:
            changed = False
            for i in range(len(self.tubes)):
                for j in range(i + 1, len(self.tubes)):
                    p, q = self.tubes[i], self.tubes[j]
                    if not _d_compatible(p.d_nm, p.sd_nm, q.d_nm, q.sd_nm):
                        continue
                    d = max(p.d_nm, q.d_nm)
                    if any(_seg_match(a, b, ra, rb, d) < math.inf for a, b in q.segs for ra, rb in p.segs):
                        self._merge(p, q)
                        del self.tubes[j]
                        merged += 1
                        changed = True
                        break
                if changed:
                    break
        return merged

    def _merge(self, p: TubeRecord, q: TubeRecord) -> None:
        """Fold record q into p: union of pieces and history, the most precise measurement wins."""
        best = p if p.sd_nm <= q.sd_nm else q
        first = p if p.uid <= q.uid else q
        p.segs = p.segs + q.segs
        p.history = p.history + q.history
        p.n_obs += q.n_obs
        pts = np.stack([pt for ab in p.segs for pt in ab])
        t = (p.b - p.a) / max(np.hypot(*(p.b - p.a)), 1e-15)
        pr = pts @ t
        p.a, p.b = pts[np.argmin(pr)], pts[np.argmax(pr)]
        p.d_nm, p.sd_nm, p.flags, p.imaging = best.d_nm, best.sd_nm, list(best.flags), best.imaging
        p.confidence = max(p.confidence, q.confidence)
        p.first_imaging = first.first_imaging
        p.uid = first.uid
        p.ipw = self._ipw(p.d_nm, p.first_imaging)
        p.evidence = self._is_evidence(p.d_nm, p.imaging)

    def _is_evidence(self, d_nm: float, imaging: str) -> bool:
        return d_nm >= min_d_evidence(imaging)

    def _ipw(self, d_nm: float, imaging: str) -> float:
        if self.detection is None:
            return 1.0
        p = float(self.detection(d_nm, imaging))
        return 1.0 / max(p, 0.1)

    # ---------------------------------------------------------------- views
    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(diameters nm, sds nm, weights) of the tubes that count as diameter evidence."""
        ev = [t for t in self.tubes if t.weight > 0]
        if not ev:
            return np.zeros(0), np.zeros(0), np.zeros(0)
        return (np.array([t.d_nm for t in ev]), np.array([t.sd_nm for t in ev]), np.array([t.weight for t in ev]))

    def censored(self) -> np.ndarray:
        """Weights of detected tubes known only to be thinner than their setting's evidence threshold."""
        return np.array([t.confidence * t.ipw for t in self.tubes if not t.evidence], float)

    def censored_limits(self) -> np.ndarray:
        """The upper diameter limit (nm) of each censored detection (same order as `censored`)."""
        return np.array([min_d_evidence(t.imaging) for t in self.tubes if not t.evidence], float)

    def n_eff(self) -> float:
        _, _, w = self.arrays()
        return float(w.sum() ** 2 / max((w ** 2).sum(), 1e-12)) if len(w) else 0.0

    def weighted_quantiles(self, q: np.ndarray) -> np.ndarray | None:
        d, _, w = self.arrays()
        if len(d) == 0:
            return None
        o = np.argsort(d)
        cw = np.cumsum(w[o])
        cw = (cw - 0.5 * w[o]) / cw[-1]
        return np.interp(q, cw, d[o])
