"""Reactor-informed Bayesian prior over diameter distributions, and its posterior given measured diameters.

Hypothesis space
----------------
Every training synthesis j contributes a *template*: its tube population as a mixture of lognormal kinds
{w_k, mu_k = ln median_k, s_k}. For a new reactor log, template j is carried over by a log-scale shift

    delta_j(eps) = beta * (ln cat_new - ln cat_j) + eps,   eps on a grid with prior N(0, tau^2),

since in the training set the dominant tube diameter scales with the catalyst particle size. The prior weight of
(j, eps) is a Gaussian kernel in standardized reactor-feature space times the eps prior. Templates are learned
offline from the *training* files only (`fit_library`) and stored in models/prior_library.json; the agent loads
that JSON and never touches any sample file's body.

Posterior
---------
Observed diameters d_i (nm, after the measurement model) with per-measurement log-noise s_m and reliability
weights r_i give a log-likelihood sum_i r_i ln p(d_i | j, eps); the mixture density uses s_k' = sqrt(s_k^2+s_m^2).
Each hypothesis' quantile function Q_{j,eps}(q) is known in closed form (mixture quantiles by bisection); under
the official 1-Wasserstein score the Bayes-optimal estimate at each q is the *posterior median* of Q(q), which is
what `estimate_quantiles` returns. A Dirichlet-process-style blend with the empirical quantiles (concentration
alpha) protects against syntheses unlike any template.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.special import logsumexp, ndtr

from cnt_autopilot.data.samples import Reactor

Q = (np.arange(1000) + 0.5) / 1000
D_MIN = 0.4  # nm: thinnest tube (the simulator and score floor diameters there)


@dataclass
class Template:
    name: str
    reactor: dict
    w: list[float]
    mu: list[float]  # ln median (nm)
    s: list[float]


@dataclass
class PriorConfig:
    beta: float = 1.0  # log-diameter shift per log-catalyst ratio (LOO-tuned on train)
    tau: float = 0.10  # prior sd of the residual log-scale shift eps (LOO-tuned)
    eps_half: float = 0.6  # eps grid half-width (ln units)
    n_eps: int = 25
    bandwidth: dict = field(default_factory=lambda: {"catalyst_nm": 0.6, "temperature_C": 1.5, "feed": 1.5, "time_min": 1.5})
    s_meas: float = 0.06  # ln-sd of the diameter measurement (overridden by measured noise when known)
    alpha: float = 40.0  # DP concentration: pseudo-count of the parametric posterior vs measured tubes
    temper: float = 1.0  # likelihood tempering (< 1 guards against an over-confident measurement model)
    contam: float = 0.0  # contamination: probability that a measurement is an artifact (log-uniform 0.4-40 nm background)


def features(r: Reactor | dict) -> np.ndarray:
    d = r.as_dict() if isinstance(r, Reactor) else r
    return np.array([math.log(d["catalyst_nm"]), d["temperature_C"] / 100.0, d["feed"] / 0.2, d["time_min"] / 10.0])


def bandwidths(cfg: PriorConfig) -> np.ndarray:
    b = cfg.bandwidth
    return np.array([b["catalyst_nm"], b["temperature_C"], b["feed"], b["time_min"]])


# ------------------------------------------------------------------------------------------------ mixture maths
def mix_cdf(x: np.ndarray, w: np.ndarray, mu: np.ndarray, s: np.ndarray) -> np.ndarray:
    """CDF of the floored lognormal mixture at x (nm); x broadcast against the component axis (last)."""
    lx = np.log(np.maximum(x, 1e-9))[..., None]
    c = (w * ndtr((lx - mu) / s)).sum(-1) / w.sum()
    return np.where(x < D_MIN, 0.0, c)


def mix_quantiles(w, mu, s, q: np.ndarray = Q, iters: int = 48) -> np.ndarray:
    """Quantiles of max(lognormal mixture, 0.4 nm) by vectorized bisection in log space."""
    w, mu, s = map(np.asarray, (w, mu, s))
    lo = np.full(q.shape, math.log(D_MIN))
    hi = np.full(q.shape, float((mu + 6 * s).max()))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        c = mix_cdf(np.exp(mid), w, mu, s)
        lo, hi = np.where(c < q, mid, lo), np.where(c < q, hi, mid)
    out = np.exp(0.5 * (lo + hi))
    return np.maximum(out, D_MIN)


def mix_logpdf(x: np.ndarray, w, mu, s) -> np.ndarray:
    """ln density of the (unfloored) lognormal mixture at x (nm)."""
    w, mu, s = map(np.asarray, (w, mu, s))
    lx = np.log(np.maximum(x, 1e-9))[:, None]
    comp = -0.5 * ((lx - mu) / s) ** 2 - np.log(s * math.sqrt(2 * math.pi)) - lx
    return logsumexp(comp + np.log(w / w.sum()), axis=1)


def weighted_median(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Per-column weighted median: values [H, Q], weights [H]."""
    order = np.argsort(values, axis=0)
    v = np.take_along_axis(values, order, axis=0)
    cw = np.cumsum(weights[order], axis=0)
    idx = (cw >= 0.5 * cw[-1]).argmax(axis=0)
    return v[idx, np.arange(values.shape[1])]


# ------------------------------------------------------------------------------------------------ library
def fit_library(paths: list[Path]) -> list[Template]:
    """Templates from TRAINING files (offline; parses truth, so evaluation-side code calls this)."""
    from cnt_autopilot.data.samples import parse_reactor
    from cnt_autopilot.evaluation.truth import kinds

    out = []
    for p in paths:
        r = parse_reactor(p.read_text(encoding="utf-8").splitlines()[0])
        ks = kinds(p)
        out.append(Template(p.stem, r.as_dict(), [k.weight for k in ks], [math.log(k.median_nm) for k in ks], [k.sigma for k in ks]))
    return out


def save_library(lib: list[Template], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([asdict(t) for t in lib], indent=1))


def load_library(path: Path) -> list[Template]:
    return [Template(**d) for d in json.loads(path.read_text())]


# ------------------------------------------------------------------------------------------------ the model
class DiameterPosterior:
    """Posterior over (template, eps) for one sample; cheap to update after every acquisition."""

    def __init__(self, reactor: Reactor, library: list[Template], cfg: PriorConfig | None = None):
        self.cfg = cfg or PriorConfig()
        self.reactor = reactor
        self.lib = library
        c = self.cfg
        f0, bw = features(reactor), bandwidths(c)
        self.eps = np.linspace(-c.eps_half, c.eps_half, c.n_eps)
        lk = np.array([-0.5 * (((features(t.reactor) - f0) / bw) ** 2).sum() for t in library])
        lcat = math.log(reactor.catalyst_nm)
        shift = np.array([c.beta * (lcat - math.log(t.reactor["catalyst_nm"])) for t in library])
        # Hypotheses h = (j, e): flattened arrays.
        J, E = np.meshgrid(np.arange(len(library)), np.arange(len(self.eps)), indexing="ij")
        self.j, self.e = J.ravel(), E.ravel()
        self.delta = shift[self.j] + self.eps[self.e]
        self.log_prior = lk[self.j] - 0.5 * (self.eps[self.e] / c.tau) ** 2
        self.log_prior -= logsumexp(self.log_prior)
        self.log_like = np.zeros_like(self.log_prior)
        self._qf: np.ndarray | None = None
        self.obs: np.ndarray = np.zeros(0)
        self.obs_w: np.ndarray = np.zeros(0)

    # hypothesis quantile functions, computed once (H x 1000)
    def quantile_functions(self) -> np.ndarray:
        if self._qf is None:
            base = [mix_quantiles(t.w, t.mu, t.s) for t in self.lib]
            # A log shift moves every quantile above the 0.4 nm floor multiplicatively; recompute floor exactly.
            qf = np.empty((len(self.j), len(Q)))
            for h, (j, d) in enumerate(zip(self.j, self.delta)):
                t = self.lib[j]
                qf[h] = mix_quantiles(t.w, np.asarray(t.mu) + d, t.s) if np.any(base[j] <= D_MIN * 1.0001) else np.maximum(base[j] * math.exp(d), D_MIN)
            self._qf = qf
        return self._qf

    def obs_loglik(self, d: np.ndarray, s_meas: np.ndarray) -> np.ndarray:
        """ln p(d_i | h) for every hypothesis h and observation i: [H, n]. Measurement noise enters as a log-normal
        error of relative sd s_meas_i, convolved into every kind (s_k' = sqrt(s_k^2 + s_meas_i^2))."""
        d = np.asarray(d, float)
        sm = np.broadcast_to(np.asarray(s_meas, float), d.shape)
        lx = np.log(np.maximum(d, 1e-9))
        out = np.empty((len(self.j), len(d)))
        for j, t in enumerate(self.lib):
            rows = np.flatnonzero(self.j == j)
            w = np.asarray(t.w) / np.sum(t.w)
            s = np.sqrt(np.asarray(t.s)[None, :] ** 2 + sm[:, None] ** 2)  # [n, K]
            mu = np.asarray(t.mu)[None, None, :] + self.delta[rows][:, None, None]  # [E, 1, K]
            comp = -0.5 * ((lx[None, :, None] - mu) / s[None]) ** 2 - np.log(s[None] * math.sqrt(2 * math.pi)) - lx[None, :, None]
            out[rows] = logsumexp(comp + np.log(w)[None, None, :], axis=2)
        eps = self.cfg.contam
        if eps > 0:  # robust likelihood: (1 - eps) p_h(d) + eps u(d)
            out = np.logaddexp(math.log1p(-eps) + out, math.log(eps) + self._log_background(d)[None, :])
        return out

    @staticmethod
    def _log_background(d: np.ndarray) -> np.ndarray:
        """Artifact density: log-uniform on [0.4, 40] nm."""
        d = np.clip(np.asarray(d, float), 0.4, 40.0)
        return -np.log(d * math.log(100.0))

    def inlier_prob(self, d: np.ndarray, s_meas: np.ndarray) -> np.ndarray:
        """Posterior probability that each measurement is a real tube rather than an artifact (1 when contam = 0)."""
        d = np.asarray(d, float)
        eps = self.cfg.contam
        if eps <= 0 or not len(d):
            return np.ones(len(d))
        saved, self.cfg.contam = eps, 0.0
        try:
            lp = self.obs_loglik(d, s_meas)  # [H, n] pure-population likelihoods
        finally:
            self.cfg.contam = saved
        w = self.post_weights()
        p_in = (1 - eps) * (w[:, None] * np.exp(lp)).sum(0)
        p_out = eps * np.exp(self._log_background(d))
        return p_in / np.maximum(p_in + p_out, 1e-300)

    def log_cdf(self, x_nm: float) -> np.ndarray:
        """ln P_h(d < x) for every hypothesis (censored observations)."""
        out = np.empty(len(self.j))
        lx = math.log(max(x_nm, 1e-9))
        for j, t in enumerate(self.lib):
            rows = np.flatnonzero(self.j == j)
            w = np.asarray(t.w) / np.sum(t.w)
            mu = np.asarray(t.mu)[None, :] + self.delta[rows][:, None]
            out[rows] = np.log(np.maximum((w[None, :] * ndtr((lx - mu) / np.asarray(t.s)[None, :])).sum(1), 1e-300))
        return out

    def update(self, diam_nm: np.ndarray, weights: np.ndarray | None = None, s_meas: float | np.ndarray | None = None,
               censored_w: np.ndarray | None = None, censor_nm: float | np.ndarray = 6.0) -> None:
        """Replace the evidence with all measurements so far (idempotent, order free). `s_meas`: relative (log)
        measurement sd, scalar or per observation; `weights`: reliability x inverse-detection-probability.
        `censored_w`: weights of tubes only known to be thinner than `censor_nm` (thin survey detections)."""
        d = np.asarray(diam_nm, float)
        r = np.ones_like(d) if weights is None else np.asarray(weights, float)
        self.obs, self.obs_w = d, r
        sm = self.cfg.s_meas if s_meas is None else s_meas
        ll = self.obs_loglik(d, sm) @ r if len(d) else np.zeros(len(self.j))
        self.censored_w, self.censor_nm = (np.zeros(0) if censored_w is None else np.asarray(censored_w, float)), censor_nm
        if len(self.censored_w):
            lim = np.broadcast_to(np.asarray(censor_nm, float), self.censored_w.shape)
            for D in np.unique(lim):  # one censoring limit per survey setting
                ll = ll + self.censored_w[lim == D].sum() * self.log_cdf(float(D))
        self.log_like = self.cfg.temper * ll

    @property
    def log_post(self) -> np.ndarray:
        lp = self.log_prior + self.log_like
        return lp - logsumexp(lp)

    def post_weights(self) -> np.ndarray:
        return np.exp(self.log_post)

    def parametric_quantiles(self) -> np.ndarray:
        """Pointwise posterior median of the quantile function (Bayes-optimal under the W1 score)."""
        w = self.post_weights()
        keep = w > 1e-6 * w.max()
        return weighted_median(self.quantile_functions()[keep], w[keep])

    def quantile_band(self, lo: float = 0.1, hi: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
        """Pointwise posterior credible band of Q(q)."""
        w, qf = self.post_weights(), self.quantile_functions()
        order = np.argsort(qf, axis=0)
        v = np.take_along_axis(qf, order, axis=0)
        cw = np.cumsum(w[order], axis=0)
        cols = np.arange(qf.shape[1])
        return v[(cw >= lo).argmax(0), cols], v[(cw >= hi).argmax(0), cols]

    def expected_w1_uncertainty(self) -> float:
        """Posterior expected W1 between the truth and our estimate (mean abs deviation from the median)."""
        w, qf = self.post_weights(), self.quantile_functions()
        med = self.parametric_quantiles()
        return float((w[:, None] * np.abs(qf - med)).sum(0).mean())

    def estimate_quantiles(self, empirical_q: np.ndarray | None = None, n_eff: float | None = None) -> np.ndarray:
        """Final quantiles: DP-style blend of the parametric posterior and the measured empirical quantiles."""
        pq = self.parametric_quantiles()
        if empirical_q is None or not n_eff:
            return pq
        lam = n_eff / (n_eff + self.cfg.alpha)
        return np.sort((1 - lam) * pq + lam * empirical_q)

    def top_templates(self, k: int = 5) -> list[tuple[str, float, float]]:
        """(template, eps, posterior weight) aggregated over eps: most probable templates."""
        w = self.post_weights()
        agg: dict[int, float] = {}
        for h, wh in enumerate(w):
            agg[self.j[h]] = agg.get(self.j[h], 0.0) + wh
        best = sorted(agg.items(), key=lambda x: -x[1])[:k]
        out = []
        for j, wj in best:
            rows = np.flatnonzero(self.j == j)
            eps = float((w[rows] * self.eps[self.e[rows]]).sum() / max(w[rows].sum(), 1e-300))
            out.append((self.lib[j].name, eps, float(wj)))
        return out
