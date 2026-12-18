import numpy as np
from cnt_autopilot.diameter.population import Population
from cnt_autopilot.simulator.controller import Observation
from cnt_autopilot.vision.measure import TubeMeasurement
from cnt_autopilot.stopping.rules import StopConfig, StopState, check

def obs(x, y, dx=1e-9, imaging="survey"):
    return Observation(np.zeros((512, 512), np.float32), dx, (x, y), 0.0, 0.5, imaging, 0.0, 0.0, {})

def tm(p0, p1, d, conf=0.9):
    return TubeMeasurement(d, d, 0.2, 0.0, 100.0, conf, [], [], np.array(p0, float), np.array(p1, float))

def test_same_tube_in_two_frames_is_one_tube():
    pop = Population()
    pop.add_frame(obs(0, 0), [tm((256, 0), (256, 511), 12.0)])  # horizontal tube across frame 1
    n, seen = pop.add_frame(obs(0.1e-6, 0), [tm((256, 0), (256, 400), 12.1)])  # overlapping view
    assert (n, seen) == (0, 1) and len(pop.tubes) == 1

def test_collinear_continuation_in_adjacent_tile_is_merged():
    pop = Population()
    pop.add_frame(obs(0, 0), [tm((256, 10), (256, 505), 15.0)])
    n, _ = pop.add_frame(obs(0.5e-6, 0), [tm((256, 8), (256, 300), 15.2)])  # next tile to the right
    assert n == 0 and len(pop.tubes) == 1

def test_thin_survey_tube_is_candidate_not_evidence():
    pop = Population()
    pop.add_frame(obs(0, 0), [tm((100, 0), (100, 511), 3.0)])
    d, _, w = pop.arrays()
    assert len(pop.tubes) == 1 and len(d) == 0

def test_stopping_rules():
    cfg = StopConfig(budget_s=10, u_target=0.1, min_value_rate=1e-3, patience=2, min_tubes=3)
    st = StopState()
    assert check(cfg, st, 11, 1, 0, 0, 1.0, 1.0, None)[0]
    assert not check(cfg, st, 1, 1, 0, 1, 0.01, 1e-6, 0.0)[0]  # too few tubes
    st = StopState()
    assert not check(cfg, st, 1, 1, 0, 5, 0.5, 1e-6, 0.5)[0]
    stop, why = check(cfg, st, 2, 2, 0, 5, 0.5, 1e-6, 0.5)
    assert stop and "worth" in why
    assert check(StopConfig(u_target=0.1, min_tubes=1), StopState(), 1, 1, 0, 5, 0.05, 1.0, 0.01)[0]

def test_curved_tube_across_three_frames_is_one_tube():
    # a tube whose heading turns 0 -> 25 -> 50 degrees across three adjacent survey tiles (dx = 1 nm)
    pop = Population()
    pop.add_frame(obs(0, 0), [tm((256, 10), (256, 500), 9.1)])
    ang = np.radians(25)
    p0 = np.array([256.0, 10.0]); p1 = p0 + 300 * np.array([np.sin(ang), np.cos(ang)])
    pop.add_frame(obs(0.5e-6, 0), [tm(p0, p1, 9.2)])
    ang2 = np.radians(50); q0 = p1 + np.array([0.0, -500.0]) + 20 * np.array([np.sin(ang2), np.cos(ang2)])
    pop.add_frame(obs(1.0e-6, 0), [tm(q0, q0 + 200 * np.array([np.sin(ang2), np.cos(ang2)]), 9.0)])
    assert len(pop.tubes) == 1, [(t.d_nm, t.n_obs) for t in pop.tubes]

def test_parallel_distinct_tubes_stay_distinct():
    pop = Population()
    pop.add_frame(obs(0, 0), [tm((100, 0), (100, 511), 9.0), tm((300, 0), (300, 511), 9.0)])
    assert len(pop.tubes) == 2

def test_censored_detections_move_mass_below_threshold():
    from cnt_autopilot.bayesian.prior import DiameterPosterior, Template, PriorConfig, Q
    from cnt_autopilot.data.samples import Reactor
    mk = lambda n, w, d: Template(n, {"catalyst_nm": 10.0, "temperature_C": 800, "feed": 0.5, "time_min": 10}, w, list(np.log(d)), [0.2] * len(d))
    lib = [mk("mono", [1.0], [10.0]), mk("bi", [0.6, 0.4], [10.0, 3.0])]
    p = DiameterPosterior(Reactor(10.0, 800, 0.5, 10), lib, PriorConfig())
    p.update(np.full(12, 10.0), s_meas=0.03)
    q20_before = np.interp(0.2, Q, p.parametric_quantiles())
    p.update(np.full(12, 10.0), s_meas=0.03, censored_w=np.ones(8), censor_nm=6.0)
    assert np.interp(0.2, Q, p.parametric_quantiles()) < 5.0 < q20_before

def test_lean_cache_keeps_metadata_and_measurements(tmp_path):
    from cnt_autopilot.data.samples import Sample, Reactor
    from cnt_autopilot.simulator.session import FrameCache
    s = Sample("train", "S0", tmp_path / "x.toml", Reactor(1, 700, 0.5, 1))
    c = FrameCache(s, 0, tmp_path)
    o = obs(1e-6, 2e-6); o.image[:] = 3.0
    c.put("k", o); c.put_meas("k", ["m"])
    c.drop_image("k")
    assert c.get("k", need_image=True) is None  # dashboard: re-acquire
    lean = c.get("k", need_image=False)
    assert lean.image.shape == (512, 512) and lean.stage == (1e-6, 2e-6) and c.get_meas("k") == ["m"]

def test_pieces_with_discordant_survey_diameters_merge_once_refined():
    """Two pieces of one long tube, first seen at survey with noisy diameters, become one record after zoom."""
    pop = Population()
    pop.add_frame(obs(0, 0, dx=2e-9, imaging="survey_wide_fast"), [tm((256, 10), (256, 200), 4.0)])
    pop.add_frame(obs(0, 0, dx=2e-9, imaging="survey_wide_fast"), [tm((256, 340), (256, 500), 5.6)])  # 280 nm further on
    assert len(pop.tubes) == 2
    pop.add_frame(obs(-0.30e-6, 0, dx=0.2e-9, imaging="zoom"), [tm((256, 0), (256, 400), 4.7)])  # zoom inside piece 1 (-491..-111 nm)
    pop.add_frame(obs(0.33e-6, 0, dx=0.2e-9, imaging="zoom"), [tm((256, 0), (256, 400), 4.72)])  # zoom inside piece 2 (169..489 nm)
    assert len(pop.tubes) == 1 and abs(pop.tubes[0].d_nm - 4.7) < 0.05

def test_reacquired_image_keeps_recorded_stage(tmp_path):
    """Re-acquiring a lean frame for display must not change its recorded stage readout (replay determinism)."""
    from cnt_autopilot.data.samples import Sample, Reactor
    from cnt_autopilot.simulator.session import FrameCache
    c = FrameCache(Sample("train", "S0", tmp_path / "x.toml", Reactor(1, 700, 0.5, 1)), 0, tmp_path)
    c.put("k", obs(1.000e-6, 2e-6)); c.put_meas("k", ["m"]); c.drop_image("k")
    c.put("k", obs(0.975e-6, 2e-6))  # same commanded position, different readout (stage play)
    assert c.get("k").stage == (1.000e-6, 2e-6) and c.get_meas("k") == ["m"]
