"""Integration with the real temtwin simulator (slow): pytest -m sim"""
import numpy as np
import pytest
from cnt_autopilot.data.samples import get_sample
from cnt_autopilot.simulator.controller import TEMController, SURVEY, ZOOM, Imaging
from cnt_autopilot.simulator.session import LiveMicroscope, ReplayMicroscope, FrameCache

pytestmark = pytest.mark.sim

def test_calibration_and_illumination():
    c = TEMController(get_sample("train", "S4"), n=128)
    o = c.acquire(Imaging("t", 50_000, -5e-7, 0.2))
    assert abs(o.dx - 20e-6 / 50_000) < 1e-15 and o.image.shape == (128, 128) and o.image.mean() > 10
    assert c.console()["obs.radius"] >= 1.15 * o.dx * 64 * np.sqrt(2)  # beam covers the field of view

def test_live_and_replay_clocks_agree(tmp_path):
    s = get_sample("train", "S4")
    live = LiveMicroscope(TEMController(s, n=128))
    rep = ReplayMicroscope(s, ctl=TEMController(s, n=128), cache=FrameCache(s, 0, tmp_path))
    plan = [((0, 0), SURVEY), ((2e-6, 0), SURVEY), ((2e-6, 1e-6), ZOOM), ((-30e-6, 5e-6), SURVEY), ((-30e-6, 5e-6), SURVEY), ((-29.5e-6, 5e-6), SURVEY)]
    for (x, y), im in plan:
        for m in (live, rep):
            m.goto(x, y); m.acquire(im)
    assert abs(live.t - rep.t) < 0.06, (live.t, rep.t)

def test_expected_cost_predicts_both_clocks(tmp_path):
    """The planner's cost model equals what the live simulator and the replay clock actually charge."""
    s = get_sample("train", "S4")
    live = LiveMicroscope(TEMController(s, n=128))
    rep = ReplayMicroscope(s, ctl=TEMController(s, n=128), cache=FrameCache(s, 0, tmp_path))
    for (x, y), im in [((0, 0), SURVEY), ((1e-6, 0), SURVEY), ((1e-6, 0), ZOOM), ((1e-6, 0), ZOOM), ((5e-6, 2e-6), SURVEY)]:
        for m in (live, rep):
            pred, t0 = m.expected_cost(im, x, y), m.t
            m.goto(x, y); m.acquire(im)
            assert abs((m.t - t0) - pred) < 0.03, (type(m).__name__, im.name, m.t - t0, pred)
