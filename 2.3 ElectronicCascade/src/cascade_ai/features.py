"""Physics-aware representations of a cascade map, for ML models and for interpretation.

canonical_map: preprocessed map on a canonical (E, nu) grid. nu from the 'edge calibration' (the gate range spans
               -NU_EDGE..+NU_EDGE, see matcher.py) or the nominal one (nu = V_g / 9.5 V).
physics_features: interpretable cascade descriptors per filling bin and per integer interval:
  ridge       energy of the strongest peak within |E| <= 60 meV         (where the main peak sits)
  upper/lower energy of the strongest peak above +4 / below -4 meV       (branch energies: Hubbard-like side bands)
  w_EF        spectral weight within |E| <= 3 meV                         (pinned peak at E_F vs gap)
  width       second moment of the spectrum                               (overall bandwidth: theta, eps)
  pinned      ridge within 4 meV of E_F; per integer interval: pinned fraction (window width), first pinned nu
  resets      fillings where the ridge jumps by > 8 meV; count and positions per interval
  gaps        upper - lower branch separation (charge gap proxy ~ U/eps)
"""
import numpy as np
from .preprocess import prep, WONG_BIAS

NU_EDGE = 3.95                      # mean nu_max of the grid cascades (3.8-4.0)
NU_CANON = np.round(np.arange(-3.8, 3.8001, 0.1), 2)       # 77 bins
E_STRIDE = 2                        # 0.8 mV -> 1.6 mV energy sampling for ML


def edge_nu(gate, nu_edge=NU_EDGE):
    gate = np.asarray(gate, float)
    step = abs(gate[1] - gate[0])
    a, b = gate[0] - 0.5 * step, gate[-1] + 0.5 * step
    return -nu_edge + 2 * nu_edge * (gate - a) / (b - a)


def nominal_nu(gate):
    return np.asarray(gate, float) / 9.5


def canonical_map(didv, gate, bias=WONG_BIAS, calib="edge"):
    """(n_E, 77) preprocessed map vs canonical nu (linear interpolation between columns)."""
    X = prep(didv, bias)
    nu = edge_nu(gate) if calib == "edge" else nominal_nu(gate)
    o = np.argsort(nu)
    nu, X = nu[o], X[:, o]
    out = np.empty((X.shape[0], len(NU_CANON)))
    for i in range(X.shape[0]):
        out[i] = np.interp(NU_CANON, nu, X[i])
    return out


def energies(bias=WONG_BIAS):
    return bias[np.abs(bias) <= 60.0]


def per_nu(C, E):
    """Per-filling descriptors of a canonical map C (n_E, n_nu)."""
    ridge = E[np.argmax(C, 0)]
    up = E > 4; lo = E < -4
    upper = E[up][np.argmax(C[up], 0)]
    lower = E[lo][np.argmax(C[lo], 0)]
    w_ef = C[np.abs(E) <= 3].mean(0) / (C.mean(0) + 1e-12)
    p = C / (C.sum(0, keepdims=True) + 1e-12)
    mu = (p * E[:, None]).sum(0)
    width = np.sqrt((p * (E[:, None] - mu) ** 2).sum(0))
    return dict(ridge=ridge, upper=upper, lower=lower, w_EF=w_ef, width=width, centroid=mu, gap=upper - lower)


def interval_features(d, nu=NU_CANON, tol=4.0, jump=8.0):
    """Per integer interval (n, n+1), n = -4..3: pinned fraction, first pinned nu, reset count, last reset."""
    pinned = np.abs(d["ridge"]) <= tol
    jumps = np.abs(np.diff(d["ridge"])) > jump
    mid = 0.5 * (nu[1:] + nu[:-1])
    out = {}
    for n in range(-4, 4):
        s = (nu >= n) & (nu < n + 1)
        sm = (mid >= n) & (mid < n + 1)
        out[f"pinfrac_{n}"] = float(pinned[s].mean()) if s.any() else 0.0
        pn = nu[s][pinned[s]]
        out[f"pinstart_{n}"] = float(pn[0] - n) if len(pn) else 1.0
        out[f"nreset_{n}"] = float(jumps[sm].sum())
        rj = mid[sm][jumps[sm]]
        out[f"reset_{n}"] = float(rj[-1] - n) if len(rj) else 1.0
        out[f"gap_{n}"] = float(np.median(d["gap"][s])) if s.any() else 0.0
        out[f"width_{n}"] = float(np.median(d["width"][s])) if s.any() else 0.0
    return out


def physics_features(didv, gate, bias=WONG_BIAS, calib="edge"):
    """Fixed-length vector + names. Symmetrised in nu -> -nu, E -> -E is NOT applied (keeps asymmetries)."""
    C = canonical_map(didv, gate, bias, calib)
    E = energies(bias)
    d = per_nu(C, E)
    vec, names = [], []
    for k in ("ridge", "upper", "lower", "w_EF", "width", "gap"):
        vec.append(d[k]); names += [f"{k}@{v:+.1f}" for v in NU_CANON]
    iv = interval_features(d)
    vec.append(np.array(list(iv.values()))); names += list(iv)
    glob = dict(mean_width=d["width"].mean(), mean_gap=np.median(d["gap"]), pin_total=np.mean(np.abs(d["ridge"]) <= 4),
                n_resets=float((np.abs(np.diff(d["ridge"])) > 8).sum()), gate_span=float(gate[-1] - gate[0]),
                n_cols=float(len(gate)), gate_mid=float(0.5 * (gate[0] + gate[-1])))
    vec.append(np.array(list(glob.values()))); names += list(glob)
    return np.concatenate(vec).astype(np.float32), names


def spectral_image(didv, gate, bias=WONG_BIAS, calib="edge"):
    """Canonical map subsampled in energy, flattened: the input of the spectral encoders."""
    C = canonical_map(didv, gate, bias, calib)[::E_STRIDE]
    return C.astype(np.float32).ravel()
