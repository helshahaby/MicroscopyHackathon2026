"""Regression on two real simulator frames shipped in tests/data (train-S2: one 17.87 nm MWCNT)."""
import json
from pathlib import Path
import numpy as np
import pytest
from cnt_autopilot.vision.measure import measure_frame, default_model

D = Path(__file__).parent / "data"

@pytest.mark.parametrize("name,tol", [("zoom_S2", 0.6), ("survey_S2", 1.2)])
def test_measures_the_known_tube(name, tol):
    z = np.load(D / f"{name}.npz"); m = json.loads(str(z["meta"]))
    tubes = measure_frame(z["image"].astype(np.float32), m["dx"])
    assert tubes, "no tube found"
    best = max(tubes, key=lambda t: t.length_nm * t.confidence)
    true = m["tubes"][0]["outer_nm"]
    assert abs(best.d_nm - true) < tol, (best.d_nm, true)
    # no spurious tubes far from the true size with high confidence
    assert all(abs(t.d_nm - true) < 3 or t.confidence < 0.5 for t in tubes)

def test_model_is_trained_on_training_samples_only():
    m = default_model()
    assert m is not None and all(s.startswith("S") for s in m.info["trained_on"])
