"""QMC reference spectra (L. Crippa, CT-HYB DMFT) and the IPT solver bias.

load_qmc('cascade_plot_2') -> (nu, w, A[nu, w]) from the three-column files (occupation = nu + 12, omega meV, A).
cascade_metrics(nu, w, A) -> pinned windows and resets per integer interval, measured on the clean spectral function:
  ridge(nu)      energy of the strongest peak within |w| <= wmax
  pinned(nu)     |ridge| <= tol meV
  window_n       width (in nu) of the pinned region inside (n, n+1)
  reset_n        filling where the ridge leaves E_F (jumps) inside (n, n+1), measured from n
"""
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .data import setup_data


@lru_cache(None)
def load_qmc(folder="cascade_plot_2", fname="aw_tot.dat"):
    d = setup_data() / "theory" / "qmc" / folder / fname
    raw = np.loadtxt(d)
    occ, w, a = raw[:, 0], raw[:, 1], raw[:, 2]
    nus = np.unique(np.round(occ - 12.0, 4))
    ws = np.unique(np.round(w, 4))
    A = np.full((len(nus), len(ws)), np.nan)
    iu = np.searchsorted(nus, np.round(occ - 12.0, 4)); iw = np.searchsorted(ws, np.round(w, 4))
    A[iu, iw] = a
    return nus, ws, A


def ridge(nu, w, A, wmax=60.0, smooth=1.0):
    sel = np.abs(w) <= wmax
    As = gaussian_filter1d(np.nan_to_num(A[:, sel]), smooth / (w[1] - w[0]), axis=1)
    return w[sel][np.argmax(As, 1)]


def cascade_metrics(nu, w, A, tol=3.0, wmax=60.0, side=(0, 1, 2, 3)):
    r = ridge(nu, w, A, wmax)
    pinned = np.abs(r) <= tol
    out = {}
    for n in side:
        s = (nu > n + 1e-6) & (nu < n + 1 - 1e-6)
        if s.sum() < 2:
            continue
        nn, pp = nu[s], pinned[s]
        dnu = np.median(np.diff(nn))
        out[f"window_{n}"] = float(pp.sum() * dnu)
        idx = np.where(pp)[0]
        out[f"pin_on_{n}"] = float(nn[idx[0]] - n) if len(idx) else np.nan
        out[f"reset_{n}"] = float(nn[idx[-1]] - n + dnu / 2) if len(idx) else np.nan
    out["mean_window"] = float(np.nanmean([v for k, v in out.items() if k.startswith("window_")]))
    out["mean_reset"] = float(np.nanmean([v for k, v in out.items() if k.startswith("reset_")]))
    return out, r
