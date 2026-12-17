"""pytest wrappers around the automated physics/numerics checks (src/validation.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import laser_profile as lp  # noqa: E402
from src import thermal_model as tm  # noqa: E402
from src import validation as val  # noqa: E402


@pytest.mark.parametrize("check", [
    val.check_zero_power, val.check_numerical_vs_analytic, val.check_timestep_convergence,
    val.check_energy_conservation, val.check_steady_state_limit, val.check_laser_profile,
    val.check_radial_solver,
])
def test_check(check):
    r = check()
    assert r["passed"], r


def test_cw_calibration_and_crosschecks():
    fit = val.cw_eels_fit()
    r = val.check_cw_calibration(fit)
    assert r["passed"], r
    assert r["implied_dEdT_within_literature"]
    lo, hi = r["k_MoSe2_literature_range"]
    assert lo <= r["k_MoSe2_implied_if_hole_limited_W_per_mK"] <= hi


def test_energy_identities_required_cases():
    X = tm.central_inputs()
    ce = {c.name: {k: float(v) for k, v in tm.evaluate(c, X).items()} for c in tm.required_cases()}
    assert val.check_energy_identities(ce)["passed"]


def test_absorbed_power_below_incident_and_not_full():
    X = tm.central_inputs()
    for c in tm.required_cases():
        r = tm.evaluate(c, X)
        assert 0 < r["P_abs_W"] < 0.15 * c.P_mW * 1e-3   # never the full incident power


def test_short_pulse_not_scaled_by_energy():
    """Peak temperature must NOT scale with pulse energy (heat loss during the pulse)."""
    X = tm.central_inputs()
    cs = tm.required_cases()
    r10, r03 = tm.evaluate(cs[1], X), tm.evaluate(cs[2], X)
    energy_ratio = r03["E_abs_J"] / r10["E_abs_J"]
    temp_ratio = r03["dT_end_K"] / r10["dT_end_K"]
    assert temp_ratio > 1.5 * energy_ratio


def test_sequential_absorptance_order_independent():
    assert np.isclose(lp.sequential_absorptance(0.05, 0.06), lp.sequential_absorptance(0.06, 0.05))
