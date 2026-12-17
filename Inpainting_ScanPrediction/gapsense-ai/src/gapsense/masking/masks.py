"""Masking engine. Convention (same as the official scar.py): mask True = MISSING pixel.

Every pattern is built from the official starter-kit primitives (``starter_kit/scar.py``) where one
exists, and calibrated to a requested missing fraction:

  random_lines   official ``random_rows`` (exact fraction)
  regular_lines  evenly spaced kept scan lines (= official ``regular_rows(keep_every=True)`` when the
                 fraction is 1-1/n; generalised to any fraction with a random phase)
  block_lines    contiguous blocks of missing scan lines (lost bursts)
  random_pixels  exact number of random missing pixels
  pixel_runs     official ``pixel_runs`` on every line, gap length tuned to the fraction
  irregular      official ``lakes`` + ``blobs`` added until the fraction is reached (damage, dust)
  mixed          official random_rows + pixel_runs + lakes until the fraction is reached
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_KIT = Path(__file__).resolve().parents[3] / "starter_kit"
if str(_KIT) not in sys.path:
    sys.path.insert(0, str(_KIT))
import scar  # noqa: E402  (official masking tool, unmodified)

PATTERNS = ["random_lines", "regular_lines", "block_lines", "random_pixels", "pixel_runs", "irregular", "mixed"]
LINE_PATTERNS = {"random_lines", "regular_lines", "block_lines"}
FRACTIONS = [0.1, 0.2, 0.4, 0.6, 0.8]


def _random_lines(shape, rng, f):
    return scar.m_random_rows(shape, rng, fraction=f)


def _regular_lines(shape, rng, f):
    H = shape[0]
    n_keep = max(1, H - int(round(H * f)))
    step = H / n_keep
    phase = rng.uniform(0, step)
    keep = np.unique(np.clip(np.floor(phase + step * np.arange(n_keep)).astype(int), 0, H - 1))
    m = np.ones(shape, bool)
    m[keep, :] = False
    # fix rounding so the count is exact
    missing_rows = np.where(m[:, 0])[0]
    need = int(round(H * f)) - len(missing_rows)
    if need < 0:
        m[rng.choice(missing_rows, -need, replace=False), :] = False
    elif need > 0:
        kept = np.where(~m[:, 0])[0]
        m[rng.choice(kept, need, replace=False), :] = True
    return m


def _block_lines(shape, rng, f, min_len=None, max_len=None):
    H = shape[0]
    target = int(round(H * f))
    min_len = min_len or max(2, H // 50)
    max_len = max_len or max(min_len + 1, H // 10)
    rows = np.zeros(H, bool)
    guard = 0
    while rows.sum() < target and guard < 10000:
        L = int(rng.integers(min_len, max_len + 1))
        s = int(rng.integers(0, H))
        rows[s:s + L] = True
        guard += 1
    extra = rows.sum() - target          # trim from block ends to hit the exact count
    if extra > 0:
        idx = np.where(rows)[0]
        ends = [i for i in idx if (i + 1 >= H or not rows[i + 1])]
        k = 0
        while extra > 0:
            e = ends[k % len(ends)]
            while e >= 0 and not rows[e]:
                e -= 1
            if e >= 0:
                rows[e] = False
                extra -= 1
            ends[k % len(ends)] = e - 1
            k += 1
    m = np.zeros(shape, bool)
    m[rows, :] = True
    return m


def _random_pixels(shape, rng, f):
    n = int(round(shape[0] * shape[1] * f))
    m = np.zeros(shape[0] * shape[1], bool)
    m[rng.choice(m.size, n, replace=False)] = True
    return m.reshape(shape)


def _pixel_runs(shape, rng, f):
    mean_len = 10.0
    mean_gap = mean_len * (1 - f) / max(f, 1e-3)
    glo, ghi = max(1, int(round(mean_gap * 0.5))), max(2, int(round(mean_gap * 1.5)))
    return scar.m_pixel_runs(shape, rng, fraction_lines=1.0, length_range=(5, 15), gap_range=(glo, ghi))


def _grow(shape, rng, f, adders, start=None):
    m = np.zeros(shape, bool) if start is None else start.copy()
    i = 0
    while m.mean() < f and i < 5000:
        m |= adders[i % len(adders)](shape, rng)
        i += 1
    return m


def _irregular(shape, rng, f):
    adders = [lambda s, r: scar.m_lakes(s, r, n_lakes=1),
              lambda s, r: scar.m_blobs(s, r, n_blobs=int(r.integers(10, 60)))]
    return _grow(shape, rng, f, adders)


def _mixed(shape, rng, f):
    start = scar.m_random_rows(shape, rng, fraction=0.4 * f)
    start |= _pixel_runs(shape, rng, 0.3 * f)
    adders = [lambda s, r: scar.m_lakes(s, r, n_lakes=1),
              lambda s, r: scar.m_random_rows(s, r, fraction=0.02)]
    return _grow(shape, rng, f, adders, start)


_FUN = dict(random_lines=_random_lines, regular_lines=_regular_lines, block_lines=_block_lines,
            random_pixels=_random_pixels, pixel_runs=_pixel_runs, irregular=_irregular, mixed=_mixed)


def make_mask(shape, pattern: str, fraction: float, seed=None) -> np.ndarray:
    """(H, W) bool, True = missing. Deterministic for a given seed."""
    if pattern not in _FUN:
        raise KeyError(f"unknown pattern {pattern!r}; choose from {PATTERNS}")
    rng = np.random.default_rng(seed)
    shape = (int(shape[0]), int(shape[1]))
    return _FUN[pattern](shape, rng, float(fraction))


def random_training_mask(shape, rng, fmin=0.1, fmax=0.85, patterns=None, weights=None):
    patterns = patterns or PATTERNS
    p = rng.choice(len(patterns), p=weights)
    f = rng.uniform(fmin, fmax)
    return make_mask(shape, patterns[p], f, seed=int(rng.integers(2**31))), patterns[p], f


def line_mask_from_rows(shape, observed_rows) -> np.ndarray:
    """Mask (True = missing) where only `observed_rows` were scanned."""
    m = np.ones(shape, bool)
    m[np.asarray(sorted(observed_rows), int), :] = False
    return m


def mask_record(clean, mask):
    """Everything to save for one masked sample (prompt section 4)."""
    observed = np.where(mask, np.nan, clean)
    return dict(ground_truth=clean, observed=observed, observation_mask=~mask,
                missing_mask=mask, reconstruction_input=np.where(mask, 0.0, clean))
