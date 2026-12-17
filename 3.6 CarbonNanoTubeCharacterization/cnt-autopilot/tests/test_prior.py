import numpy as np
import pytest
from cnt_autopilot.bayesian.prior import mix_quantiles, mix_cdf, weighted_median, DiameterPosterior, Template, PriorConfig, Q
from cnt_autopilot.data.samples import Reactor

def test_mixture_quantiles_match_monte_carlo():
    w, mu, s = np.array([0.6, 0.4]), np.log([1.4, 8.0]), np.array([0.2, 0.15])
    rng = np.random.default_rng(0); k = rng.choice(2, 400_000, p=w)
    x = np.maximum(np.exp(mu[k] + s[k] * rng.standard_normal(len(k))), 0.4)
    assert np.abs(mix_quantiles(w, mu, s) - np.quantile(x, Q)).mean() < 0.02
    assert abs(mix_cdf(np.array([1.4]), w, mu, s)[0] - 0.3) < 0.01

def test_weighted_median():
    v = np.array([[1.0], [2.0], [10.0]])
    assert weighted_median(v, np.array([0.2, 0.5, 0.3]))[0] == 2.0

def _lib():
    mk = lambda n, cat, d: Template(n, {"catalyst_nm": cat, "temperature_C": 800, "feed": 0.5, "time_min": 10}, [1.0], [np.log(d)], [0.2])
    return [mk("a", 2.0, 1.7), mk("b", 10.0, 8.5), mk("c", 15.0, 12.7)]

def test_prior_follows_catalyst_and_posterior_learns():
    r = Reactor(10.0, 800, 0.5, 10)
    p = DiameterPosterior(r, _lib(), PriorConfig())
    med0 = np.interp(0.5, Q, p.parametric_quantiles())
    assert 7.5 < med0 < 9.5
    u0 = p.expected_w1_uncertainty()
    p.update(np.full(30, 10.5), s_meas=0.03)
    med1 = np.interp(0.5, Q, p.parametric_quantiles())
    assert med1 > med0 and p.expected_w1_uncertainty() < u0
