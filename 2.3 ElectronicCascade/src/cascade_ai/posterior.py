"""From per-candidate scores to a posterior over the 86 grid models, and a Bayes decision for the near-hit score.

posterior: p(c | map) ~ exp(tau * score_c), tau calibrated by maximum likelihood on synthetic items with known answers.

decision: the official near-hit counts |dtheta| <= 0.02, |deps| <= 1, same w0/w1, so the best point estimate is the
(theta, eps, w0w1) that maximises the posterior mass inside that window, not the posterior mode. Searched over a fine
grid of (theta, eps) for every w0/w1 (any number is accepted by the scorer).

uncertainty: posterior standard deviations (floored), and the near-hit probability of the chosen point as a confidence.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from .data import labels_array

LAB = labels_array()                 # (86, 3) theta, eps, w0w1
TH_CAND = np.round(np.arange(1.00, 1.1001, 0.005), 4)
EP_CAND = np.round(np.arange(4.0, 10.001, 0.25), 3)
W_CAND = np.array([0.7, 0.8, 0.9])


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def fit_temperature(scores, y):
    """ML temperature for p ~ exp(tau*s); y = true class indices."""
    s = scores - scores.max(1, keepdims=True)
    def nll(lt):
        p = softmax(np.exp(lt) * s)
        return -np.mean(np.log(p[np.arange(len(y)), y] + 1e-12))
    r = minimize_scalar(nll, bounds=(0, 12), method="bounded")
    return float(np.exp(r.x))


def near_mass(post):
    """Posterior mass inside the near-hit window for every candidate point: (n, |W|, |TH|, |EP|)."""
    th, ep, w = LAB[:, 0], LAB[:, 1], LAB[:, 2]
    inth = (np.abs(TH_CAND[:, None] - th[None, :]) <= 0.0205).astype(float)   # (TH, 86)
    inep = (np.abs(EP_CAND[:, None] - ep[None, :]) <= 1.0001).astype(float)   # (EP, 86)
    out = []
    for wv in W_CAND:
        mw = post * (np.abs(w - wv) < 1e-6)[None, :]                         # (n, 86)
        out.append(np.einsum("tc,ec,nc->nte", inth, inep, mw))
    return np.stack(out, 1)


SIGMA_FLOOR = dict(theta=0.010, eps=0.5, w0w1=0.03)   # one grid step / 2: a 2-sigma interval reaches the next grid node


def _idx(grid, x):
    return int(np.argmin(np.abs(grid - x)))


def decide(post, keep_map_tol=0.01, floor=SIGMA_FLOOR):
    """Bayes-optimal point for the near-hit criterion + sigmas + confidence.

    The MAP grid point is kept unless another point has at least `keep_map_tol` more near-hit mass (keeps exact hits
    when the posterior is sharp; moves only when it pays). Sigmas: posterior sd combined with a floor of half a grid step.
    """
    nm = near_mass(post)
    n = len(post)
    mean_th = post @ LAB[:, 0]; mean_ep = post @ LAB[:, 1]; mean_w = post @ LAB[:, 2]
    sd_th = np.sqrt(np.clip(post @ LAB[:, 0] ** 2 - mean_th ** 2, 0, None))
    sd_ep = np.sqrt(np.clip(post @ LAB[:, 1] ** 2 - mean_ep ** 2, 0, None))
    sd_w = np.sqrt(np.clip(post @ LAB[:, 2] ** 2 - mean_w ** 2, 0, None))
    out = []
    for i in range(n):
        m = nm[i]
        k = int(np.argmax(post[i]))
        wi, t, e = _idx(W_CAND, LAB[k, 2]), _idx(TH_CAND, LAB[k, 0]), _idx(EP_CAND, LAB[k, 1])
        if m.max() > m[wi, t, e] + keep_map_tol:
            best = m.max()
            cand = np.argwhere(m >= best - 1e-9)
            d = [((TH_CAND[tt] - mean_th[i]) / 0.02) ** 2 + ((EP_CAND[ee] - mean_ep[i]) / 1.0) ** 2 for _, tt, ee in cand]
            wi, t, e = cand[int(np.argmin(d))]
        out.append(dict(theta=float(TH_CAND[t]), eps=float(EP_CAND[e]), w0w1=float(W_CAND[wi]), p_near=float(m[wi, t, e]),
                        p_map=float(post[i, k]),
                        theta_sigma=float(np.hypot(sd_th[i], floor["theta"])), eps_sigma=float(np.hypot(sd_ep[i], floor["eps"])),
                        w0w1_sigma=float(np.hypot(sd_w[i], floor["w0w1"])), map_index=k))
    return out
