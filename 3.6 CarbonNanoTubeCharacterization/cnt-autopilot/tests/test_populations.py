import numpy as np

from cnt_autopilot.reporting.populations import find_populations


def lognormal_quantiles(parts, n=1000):
    rng = np.random.default_rng(0)
    d = np.concatenate([m * np.exp(s * rng.standard_normal(int(n * w))) for m, s, w in parts])
    return np.quantile(d, (np.arange(1000) + 0.5) / 1000)


def test_bimodal_found_with_masses():
    q = lognormal_quantiles([(7.7, 0.12, 0.72), (17.4, 0.10, 0.28)])
    _, dens, pops = find_populations(q)
    assert len(pops) == 2
    assert abs(pops[0]["median_nm"] - 7.7) < 0.6 and abs(pops[1]["median_nm"] - 17.4) < 1.5
    assert abs(pops[0]["mass"] - 0.72) < 0.05 and abs(sum(p["mass"] for p in pops) - 1) < 1e-6
    assert (dens >= 0).all()


def test_unimodal_is_one_population():
    q = lognormal_quantiles([(12.0, 0.25, 1.0)])
    assert len(find_populations(q)[2]) == 1


def test_tiny_bump_is_not_a_population():
    q = lognormal_quantiles([(8.0, 0.12, 0.97), (25.0, 0.05, 0.03)])
    assert len(find_populations(q)[2]) == 1
