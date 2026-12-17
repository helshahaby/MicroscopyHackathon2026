"""Training-time sampling: random crops of training images + masks from a pre-generated bank.

Masks are drawn from a bank generated once with the masking engine (all patterns, missing fraction
U(0.1, 0.85)), then randomly flipped/rolled. Generating irregular masks on the fly is CPU-bound;
the bank keeps the GPU busy without extra DataLoader workers (this machine is RAM-limited).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from gapsense.data.catalog import Normaliser, load_image
from gapsense.masking.masks import PATTERNS, make_mask


class MaskBank:
    def __init__(self, masks: np.ndarray, patterns: np.ndarray, fractions: np.ndarray):
        self.masks, self.patterns, self.fractions = masks, patterns, fractions

    @classmethod
    def build(cls, n=6000, size=128, seed=12345, fmin=0.1, fmax=0.85, patterns=None):
        patterns = patterns or PATTERNS
        rng = np.random.default_rng(seed)
        M, P, Fr = [], [], []
        for i in range(n):
            p = patterns[i % len(patterns)]
            f = rng.uniform(fmin, fmax)
            M.append(make_mask((size, size), p, f, seed=int(rng.integers(2**31))))
            P.append(p)
            Fr.append(f)
        return cls(np.stack(M), np.array(P), np.array(Fr))

    def save(self, path):
        np.savez_compressed(path, masks=np.packbits(self.masks, axis=-1), shape=self.masks.shape,
                            patterns=self.patterns, fractions=self.fractions)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        shape = tuple(d["shape"])
        masks = np.unpackbits(d["masks"], axis=-1)[..., :shape[-1]].astype(bool)
        return cls(masks, d["patterns"], d["fractions"])

    @classmethod
    def get(cls, path, **kw):
        path = Path(path)
        if path.exists():
            return cls.load(path)
        bank = cls.build(**kw)
        path.parent.mkdir(parents=True, exist_ok=True)
        bank.save(path)
        return bank

    def sample(self, rng, k):
        idx = rng.integers(0, len(self.masks), k)
        out = self.masks[idx].copy()
        for j in range(k):
            if rng.random() < 0.5:
                out[j] = out[j, :, ::-1]
            if rng.random() < 0.5:
                out[j] = out[j, ::-1, :]
            out[j] = np.roll(out[j], int(rng.integers(0, out.shape[-1])), axis=1)
        return out


class PatchSampler:
    """Random patches from a list of catalog rows. If `temporal`, also returns the previous frame
    (same sequence, frame-1) cropped at the same location - past frames only."""

    def __init__(self, rows, temporal=False):
        self.temporal = temporal
        self.imgs, self.prev = [], []
        rows = list(rows)
        by_key = {(r.sequence, r.frame): r for r in rows}
        cache = {}

        def get(r):
            if r.file not in cache:
                a = load_image(r)
                cache[r.file] = Normaliser.fit(a).fwd(a)
            return cache[r.file]

        for r in rows:
            if temporal:
                p = by_key.get((r.sequence, r.frame - 1))
                if p is None:
                    continue
                self.prev.append(get(p))
            self.imgs.append(get(r))
        if not self.imgs:
            raise ValueError("no training samples")

    @classmethod
    def from_arrays(cls, arrays):
        self = cls.__new__(cls)
        self.temporal, self.prev = False, []
        self.imgs = [Normaliser.fit(a).fwd(a) for a in arrays]
        return self

    def sample(self, rng, k, size):
        X, Pv = [], []
        for _ in range(k):
            i = int(rng.integers(len(self.imgs)))
            a = self.imgs[i]
            H, W = a.shape
            y, x = int(rng.integers(0, H - size + 1)), int(rng.integers(0, W - size + 1))
            fy, fx = rng.random() < 0.5, rng.random() < 0.5
            def crop(b):
                c = b[y:y + size, x:x + size]
                if fy:
                    c = c[::-1]
                if fx:
                    c = c[:, ::-1]
                return c
            X.append(crop(a))
            if self.temporal:
                Pv.append(crop(self.prev[i]))
        X = np.stack(X)[:, None].astype(np.float32)
        Pv = np.stack(Pv)[:, None].astype(np.float32) if self.temporal else None
        return X, Pv
