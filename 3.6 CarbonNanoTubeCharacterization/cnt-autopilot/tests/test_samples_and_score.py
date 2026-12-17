import subprocess, sys
import numpy as np
import pytest
from cnt_autopilot.data.samples import list_samples, parse_reactor, get_sample
from cnt_autopilot.evaluation.truth import score, w1, Q
from conftest import DATA

def test_parse_reactor():
    r = parse_reactor("# reactor: catalyst_nm = 4.5, temperature_C = 736, feed = 0.66, time_min = 10.9")
    assert (r.catalyst_nm, r.temperature_C, r.feed, r.time_min) == (4.5, 736, 0.66, 10.9)
    with pytest.raises(ValueError):
        parse_reactor("name = 'x'")

@pytest.mark.needs_data
def test_splits_and_sealed_specimen():
    assert len(list_samples("train")) == 33 and len(list_samples("eval")) == 25
    s = get_sample("eval", "S1")
    assert "sealed" in repr(s.specimen) and "[[cnt" not in repr(s.specimen) and "[[cnt" not in str(s.specimen)

@pytest.mark.needs_data
def test_score_reproduces_official(tmp_path):
    rng = np.random.default_rng(3)
    est = {s.sid: rng.lognormal(np.log(s.reactor.catalyst_nm), 0.3, 40) for s in list_samples("eval")}
    del est["S5"]  # a missing sample scores as zeros in both
    f = tmp_path / "e.npz"; np.savez(f, **est)
    out = subprocess.run([sys.executable, str(DATA / "score.py"), str(f), str(DATA / "eval")], capture_output=True, text=True, check=True).stdout.split()
    off = dict(zip(out[::2], map(float, out[1::2])))
    mine = score(est, "eval")
    assert max(abs(mine[k] - off[k]) for k in off) <= 5e-4  # official prints 3 decimals

def test_w1_basic():
    t = np.quantile(np.random.default_rng(0).lognormal(0, 0.3, 10_000), Q)
    assert w1(t, t) < 0.01  # re-quantiling a quantile grid interpolates slightly
    assert abs(w1([], t) - t.mean()) < 1e-12
