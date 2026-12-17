"""Classical reconstruction baselines. All take (image, mask True=missing) and return a full image
in which measured pixels are returned unchanged (data consistency)."""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.interpolate import griddata


def _consistent(img, mask, rec):
    out = np.array(img, dtype=np.float64, copy=True)
    out[mask] = rec[mask]
    return out


def nearest(img, mask):
    if not mask.any():
        return np.asarray(img, np.float64)
    _, (iy, ix) = ndimage.distance_transform_edt(mask, return_indices=True)
    return _consistent(img, mask, np.asarray(img, np.float64)[iy, ix])


def _full_rows(mask):
    rows = mask.all(axis=1)
    return rows if (mask[~rows].sum() == 0) else None


def linear(img, mask):
    """Line masks: 1-D linear interpolation along the slow-scan axis (per column) between measured
    lines - the natural interpolation for skipped scan lines. Other masks: 2-D Delaunay linear
    interpolation from the measured pixels bordering the gaps (nearest outside the hull)."""
    img = np.asarray(img, np.float64)
    if not mask.any():
        return img.copy()
    rows = _full_rows(mask)
    if rows is not None:
        obs = np.where(~rows)[0]
        if len(obs) == 0:
            return np.full_like(img, 0.0)
        y = np.arange(img.shape[0])
        rec = np.empty_like(img)
        for c in range(img.shape[1]):
            rec[:, c] = np.interp(y, obs, img[obs, c])
        return _consistent(img, mask, rec)
    border = ndimage.binary_dilation(mask, iterations=1) & ~mask
    if border.sum() < 4:
        return nearest(img, mask)
    pts = np.argwhere(border)
    q = np.argwhere(mask)
    vals = griddata(pts, img[border], q, method="linear")
    bad = np.isnan(vals)
    rec = nearest(img, mask)
    vals[bad] = rec[mask][bad]
    rec[q[:, 0], q[:, 1]] = vals
    return _consistent(img, mask, rec)


def _cv2_inpaint(img, mask, flag, radius=3):
    import cv2
    img = np.asarray(img, np.float64)
    lo, hi = img[~mask].min(), img[~mask].max()
    # 16-bit input: OpenCV's Telea returns garbage for float32 input (verified), uint16 is supported
    a = np.round(np.clip((img - lo) / (hi - lo + 1e-12), 0, 1) * 65535).astype(np.uint16)
    a[mask] = 0
    r = cv2.inpaint(a, mask.astype(np.uint8), radius, flag).astype(np.float64) / 65535
    return _consistent(img, mask, r * (hi - lo) + lo)


def telea(img, mask):
    import cv2
    return _cv2_inpaint(img, mask, cv2.INPAINT_TELEA)


def navier_stokes(img, mask):
    import cv2
    return _cv2_inpaint(img, mask, cv2.INPAINT_NS)


def biharmonic(img, mask):
    from skimage.restoration import inpaint_biharmonic
    img = np.asarray(img, np.float64)
    a = img.copy()
    a[mask] = 0
    return _consistent(img, mask, inpaint_biharmonic(a, mask))


def laplace(img, mask):
    """Exact Laplace (membrane / harmonic) inpainting: solves the discrete 8-neighbour Laplace
    equation in the gaps with measured pixels as Dirichlet boundary values (sparse direct solve).
    Same operator as the network's conjugate-gradient pre-fill."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve
    img = np.asarray(img, np.float64)
    if not mask.any():
        return img.copy()
    H, W = img.shape
    idx = -np.ones((H, W), int)
    q = np.argwhere(mask)
    idx[mask] = np.arange(len(q))
    rows, cols, vals = [], [], []
    b = np.zeros(len(q))
    deg = np.zeros(len(q))
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            yy, xx = q[:, 0] + dy, q[:, 1] + dx
            ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
            deg += ok
            n = np.where(ok)[0]
            nb = idx[yy[n], xx[n]]
            unk = nb >= 0
            rows.append(n[unk]); cols.append(nb[unk]); vals.append(-np.ones(unk.sum()))
            b[n[~unk]] += img[yy[n[~unk]], xx[n[~unk]]]
    rows.append(np.arange(len(q))); cols.append(np.arange(len(q))); vals.append(deg)
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(q),) * 2).tocsr()
    rec = img.copy()
    rec[mask] = spsolve(A, b)
    return _consistent(img, mask, rec)


BASELINES = {"laplace": laplace, "nearest": nearest, "linear": linear, "telea": telea, "navier_stokes": navier_stokes,
             "biharmonic": biharmonic}
