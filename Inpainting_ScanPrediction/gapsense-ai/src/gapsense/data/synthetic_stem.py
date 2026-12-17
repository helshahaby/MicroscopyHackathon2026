"""SYNTHETIC HAADF-STEM-like lattice images.

The official challenge dataset (Zenodo 24306933) contains only SICM images. To develop and test the
STEM-specific parts (Fourier loss, lattice spacing/orientation preservation) we generate synthetic
atomic-resolution images with known ground-truth lattice parameters. Every result obtained on these
images is labelled "synthetic STEM" and is never reported as a result on real STEM data.

Image model: Gaussian atomic columns on a square or hexagonal lattice with random spacing,
orientation, column-intensity variation, vacancies, a smooth background, slow-scan jitter
(row shifts, a common STEM distortion) and Poisson-Gaussian noise.
"""
from __future__ import annotations

import numpy as np


def synth_stem(size=256, rng=None, lattice=None, spacing=None, angle=None, noise=True):
    rng = np.random.default_rng(rng)
    lattice = lattice or rng.choice(["square", "hexagonal"])
    a = spacing or float(rng.uniform(9, 16))           # px
    theta = np.deg2rad(angle if angle is not None else rng.uniform(0, 180))
    if lattice == "square":
        v1, v2 = np.array([a, 0.0]), np.array([0.0, a])
    else:
        v1, v2 = np.array([a, 0.0]), np.array([a / 2, a * np.sqrt(3) / 2])
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    v1, v2 = R @ v1, R @ v2
    n = int(2 * size / a) + 4
    ii, jj = np.meshgrid(np.arange(-n, n), np.arange(-n, n), indexing="ij")
    P = ii.reshape(-1, 1) * v1 + jj.reshape(-1, 1) * v2 + size / 2
    keep = (P[:, 0] > -3 * a) & (P[:, 0] < size + 3 * a) & (P[:, 1] > -3 * a) & (P[:, 1] < size + 3 * a)
    P = P[keep]
    P = P[rng.random(len(P)) > rng.uniform(0.0, 0.04)]                     # vacancies
    amp = rng.normal(1.0, 0.08, len(P))
    if rng.random() < 0.5:                                                   # two sublattice species
        amp *= np.where((np.round(P[:, 0] / a) + np.round(P[:, 1] / a)) % 2 == 0, 1.0, rng.uniform(0.5, 0.8))
    sigma = a * rng.uniform(0.14, 0.22)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    shift = np.cumsum(rng.normal(0, 0.08, size))                             # slow-scan jitter per row
    xx = xx + shift[:, None]
    img = np.zeros((size, size))
    r = int(4 * sigma) + 1
    for (px, py), A in zip(P, amp):
        x0, y0 = int(round(px)), int(round(py))
        ys, xs = slice(max(0, y0 - r), min(size, y0 + r + 1)), slice(max(0, x0 - r - 3), min(size, x0 + r + 4))
        if ys.start >= ys.stop or xs.start >= xs.stop:
            continue
        img[ys, xs] += A * np.exp(-((xx[ys, xs] - px) ** 2 + (yy[ys, xs] - py) ** 2) / (2 * sigma ** 2))
    bg = rng.uniform(0, 0.15) * (yy / size) + rng.uniform(0, 0.1)
    img = img + bg
    if noise:
        dose = rng.uniform(30, 120)
        img = rng.poisson(np.clip(img, 0, None) * dose) / dose + rng.normal(0, 0.02, img.shape)
    meta = dict(lattice=str(lattice), spacing_px=a, angle_deg=float(np.rad2deg(theta) % 180), sigma_px=sigma)
    return img.astype(np.float32), meta


def make_set(n, size=256, seed=0):
    rng = np.random.default_rng(seed)
    out = [synth_stem(size, rng) for _ in range(n)]
    return np.stack([o[0] for o in out]), [o[1] for o in out]
