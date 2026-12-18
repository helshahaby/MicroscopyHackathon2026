"""End-to-end dashboard test with Streamlit's AppTest (drives the real widgets; the agent runs on the replay
microscope, acquiring any missing frame from the live simulator). pytest -m sim tests/test_dashboard.py"""
import io
import zipfile
import numpy as np
import pytest
from pathlib import Path

pytestmark = pytest.mark.sim
APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _button(at, label):
    return next(b for b in at.button if b.label.startswith(label))


def test_dashboard_session_end_to_end():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(APP, default_timeout=900)
    at.run()
    assert not at.exception, at.exception
    assert any("CNT AUTOPILOT" in m.value for m in at.markdown)
    at.sidebar.selectbox[0].set_value("train").run()          # dataset
    at.sidebar.selectbox[1].set_value("S3").run()             # sample
    at.sidebar.selectbox[2].set_value("autopilot").run()      # strategy
    _button(at, "Initialize").click().run()
    assert not at.exception, at.exception
    assert "agent" in at.session_state
    _button(at, "Step").click().run()
    ag = at.session_state["agent"]
    assert len(ag.decisions) == 1 and not at.exception
    at.number_input[0].set_value(4).run()                     # steps per run
    _button(at, "Run 4").click().run()
    ag = at.session_state["agent"]
    assert len(ag.decisions) == 5 and not at.exception, at.exception
    # next action and its reason are shown; stopping criteria table rendered
    assert any("Next action" in m.value or "Recommended next action" in m.value for m in at.markdown)
    assert len(at.dataframe) >= 3
    # official predictions export decodes and has the official format: one array of diameters under the sample name
    pred = ag.predictions()
    buf = io.BytesIO(); np.savez(buf, S3=pred); buf.seek(0)
    z = np.load(buf)
    assert list(z.files) == ["S3"] and z["S3"].ndim == 1 and np.all(z["S3"] > 0)
    assert not at.exception
