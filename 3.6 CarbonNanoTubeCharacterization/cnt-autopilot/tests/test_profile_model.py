import numpy as np
from cnt_autopilot.diameter.profile_model import chord, fit_profile, model_curve

def test_chord_geometry():
    u = np.array([0.0, 2.0, 4.9, 6.0])
    t = chord(u, 5.0, 4.0)
    assert np.isclose(t[0], 2.0) and t[1] > t[0] and t[3] == 0.0

def test_fit_recovers_outer_radius():
    rng = np.random.default_rng(1)
    u = np.arange(-60, 60.01, 0.5)
    from cnt_autopilot.diameter.profile_model import ProfileFit
    truth = ProfileFit(1.5, 20.0, 15.0, 2.0, np.array([1.0, 0.0, -0.01, 0.6]), 0, 1, 1, 1, True)
    y = model_curve(u, truth) + rng.normal(0, 0.01, len(u))
    f = fit_profile(u, y, r0=18.0, noise=0.01, wall=1.7, s0=2.0)
    assert f.ok and abs(f.r_o - 20.0) < 0.6 and abs(f.c - 1.5) < 0.6
