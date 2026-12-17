"""Distribution-aware value of information: how much would one more measurement shrink our expected W1 error?

The estimate we report is a blend of the parametric posterior (pointwise posterior median of the quantile
function) and the measured empirical quantiles. Its expected error is approximated by

    U = (1 - lam) U_param(w) + lam U_emp(n_eff),     lam = n_eff / (n_eff + alpha),

with U_param(w) = sum_h w_h mean_q |Q_h(q) - median_w Q(q)|  (posterior expected W1 to the truth) and
U_emp = c * MAD(d) / sqrt(n_eff) + noise term (sampling error of an empirical quantile function).

Preposterior analysis: for an action that would add (or refine) a tube measurement with relative noise s, draw
d* from the posterior predictive (conditioned on what is already known about that tube, e.g. its coarse survey
diameter), update the hypothesis weights with p(d* | h, s), recompute U; the value is U_now - E[U_after]. This is
what makes the acquisition distribution-aware: a measurement is worth what it changes in the WHOLE quantile
function, not in the mean or the count.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import logsumexp

from cnt_autopilot.bayesian.prior import DiameterPosterior

QSUB = slice(5, 1000, 10)  # 100 of the 1000 score quantiles


class Planner:
    def __init__(self, post: DiameterPosterior, rng: np.random.Generator, max_h: int = 150):
        self.post = post
        self.rng = rng
        lw = post.log_post
        order = np.argsort(-lw)[:max_h]
        keep = order[lw[order] > lw[order[0]] - 12]
        self.h = keep
        self.lw = lw[keep] - logsumexp(lw[keep])
        self.qf = post.quantile_functions()[keep][:, QSUB]

    # ------------------------------------------------------------- uncertainty of the parametric estimate
    def u_param(self, lw: np.ndarray | None = None) -> float:
        lw = self.lw if lw is None else lw
        w = np.exp(lw - logsumexp(lw))
        o = np.argsort(self.qf, axis=0)
        v = np.take_along_axis(self.qf, o, 0)
        cw = np.cumsum(w[o], 0)
        med = v[(cw >= 0.5).argmax(0), np.arange(v.shape[1])]
        return float((w[:, None] * np.abs(self.qf - med)).sum(0).mean())

    def loglik(self, d: np.ndarray, s_rel: np.ndarray) -> np.ndarray:
        """[h_kept, n] log-likelihoods of hypothetical observations."""
        return self.post.obs_loglik(np.atleast_1d(d), np.atleast_1d(s_rel))[self.h]

    def predictive(self, k: int, lw: np.ndarray | None = None) -> np.ndarray:
        """k draws of a TRUE tube diameter from the posterior predictive."""
        lw = self.lw if lw is None else lw
        w = np.exp(lw - logsumexp(lw))
        hs = self.rng.choice(len(w), size=k, p=w)
        out = np.empty(k)
        for i, hh in enumerate(hs):
            h = self.h[hh]
            t = self.post.lib[self.post.j[h]]
            ww = np.asarray(t.w) / np.sum(t.w)
            c = self.rng.choice(len(ww), p=ww)
            out[i] = max(math.exp(t.mu[c] + self.post.delta[h] + t.s[c] * self.rng.standard_normal()), 0.4)
        return out

    # ------------------------------------------------------------- values
    def value_new_tube(self, s_rel_of_d, k: int = 8, temper: float = 1.0) -> tuple[float, float]:
        """Expected drop of U_param from one NEW tube measured with relative noise s_rel_of_d(d).
        Returns (value, mean predictive diameter)."""
        u0 = self.u_param()
        d_true = self.predictive(k)
        s = np.array([s_rel_of_d(x) for x in d_true])
        d_obs = d_true * np.exp(s * self.rng.standard_normal(k))
        ll = self.loglik(d_obs, s)  # [h, k]
        u1 = np.mean([self.u_param(self.lw + temper * ll[:, i]) for i in range(k)])
        return max(u0 - u1, 0.0), float(d_true.mean())

    def value_refine(self, d_coarse: float, s_coarse: float, s_fine_of_d, k: int = 6, temper: float = 1.0) -> float:
        """Expected drop of U_param when a tube already measured as (d_coarse, s_coarse) is re-measured finely."""
        u0 = self.u_param()
        ll_c = self.loglik(np.array([d_coarse]), np.array([s_coarse]))[:, 0]
        lw_minus = self.lw - temper * ll_c  # evidence without the coarse observation
        # true d | coarse obs: predictive draws re-weighted by the coarse likelihood
        cand = self.predictive(4 * k, lw_minus)
        lwt = -0.5 * ((np.log(cand) - math.log(max(d_coarse, 0.3))) / max(s_coarse, 1e-3)) ** 2
        p = np.exp(lwt - lwt.max())
        p /= p.sum()
        d_true = self.rng.choice(cand, size=k, p=p)
        s = np.array([s_fine_of_d(x) for x in d_true])
        d_obs = d_true * np.exp(s * self.rng.standard_normal(k))
        ll = self.loglik(d_obs, s)
        u1 = np.mean([self.u_param(lw_minus + temper * ll[:, i]) for i in range(k)])
        return max(u0 - u1, 0.0)


def u_empirical(d: np.ndarray, w: np.ndarray, sd: np.ndarray) -> float:
    """Sampling error of the weighted empirical quantile function (W1 scale), plus residual measurement noise."""
    if len(d) < 2:
        return math.inf
    n_eff = w.sum() ** 2 / max((w ** 2).sum(), 1e-12)
    med = np.median(d)
    mad = np.average(np.abs(d - med), weights=w)
    return float(1.0 * mad / math.sqrt(n_eff) + 0.3 * np.average(sd, weights=w))


def blend_lambda(n_eff: float, alpha: float) -> float:
    return n_eff / (n_eff + alpha) if n_eff > 0 else 0.0
