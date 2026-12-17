import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gapsense.acquisition.planner import (STRATEGIES, PlannerInput, ScanSimulator, initial_rows,  # noqa: E402
                                          run_loop)
from gapsense.evaluation.metrics import calibration_metrics, evaluate_case, lattice_metrics  # noqa: E402
from gapsense.masking.masks import LINE_PATTERNS, PATTERNS, make_mask  # noqa: E402
from gapsense.models.baselines import BASELINES  # noqa: E402
from gapsense.uncertainty.calibration import fit_scale  # noqa: E402


def smooth_img(shape=(64, 96), seed=0):
    rng = np.random.default_rng(seed)
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(rng.normal(size=shape), 3) * 1000 + 5000


@pytest.mark.parametrize("pattern", PATTERNS)
@pytest.mark.parametrize("f", [0.1, 0.4, 0.8])
def test_mask_fraction_and_determinism(pattern, f):
    m1 = make_mask((200, 300), pattern, f, seed=7)
    m2 = make_mask((200, 300), pattern, f, seed=7)
    assert m1.dtype == bool and np.array_equal(m1, m2)
    tol = 0.006 if pattern in LINE_PATTERNS or pattern == "random_pixels" else 0.08
    assert abs(m1.mean() - f) <= tol, (pattern, f, m1.mean())
    if pattern in LINE_PATTERNS:
        assert np.all(m1.all(1) | ~m1.any(1)), "line masks must remove whole lines"


@pytest.mark.parametrize("method", ["nearest", "linear", "telea", "navier_stokes"])
def test_baselines_keep_measured_pixels(method):
    img = smooth_img()
    for p in ("random_lines", "irregular"):
        m = make_mask(img.shape, p, 0.4, seed=1)
        rec = BASELINES[method](np.where(m, 0, img), m)
        assert np.array_equal(rec[~m], img[~m])
        assert np.isfinite(rec).all()
        assert evaluate_case(img, rec, m)["PSNR"] > 20


def test_official_metric_perfect():
    img = smooth_img()
    m = make_mask(img.shape, "random_lines", 0.5, seed=0)
    s = evaluate_case(img, img.copy(), m)
    assert s["MSE"] == 0 and s["SSIM"] == pytest.approx(1.0)


def test_calibration_scale_hits_nominal():
    rng = np.random.default_rng(0)
    std = rng.uniform(0.5, 2, 20000)
    err = np.abs(rng.normal(0, 1, 20000) * std * 3.0)            # 3x overconfident
    s = fit_scale(err, std)
    assert s == pytest.approx(3.0, rel=0.05)
    gt = np.zeros((100, 200)); mean = np.zeros_like(gt); mask = np.ones_like(gt, bool)
    sd = np.ones_like(gt)
    e = rng.normal(0, 1, gt.shape)
    c = calibration_metrics(gt + e, mean, sd, mask)
    assert abs(c["cov_90"] - 0.90) < 0.02


def _recon_linear(measured, mask):
    rec = BASELINES["linear"](measured, mask)
    from scipy.ndimage import distance_transform_edt
    return rec, distance_transform_edt(mask)                    # std ~ distance to measured line


@pytest.mark.parametrize("strategy", ["regular", "uncertainty", "uncertainty_structure", "random"])
def test_planner_never_sees_hidden_ground_truth(strategy):
    """Changing the hidden (unmeasured) pixels must not change which lines are selected."""
    gt = smooth_img((80, 64))
    init = initial_rows(80, 0.3)
    gt2 = gt.copy()
    hidden = np.setdiff1d(np.arange(80), init)
    gt2[hidden] = np.random.default_rng(5).normal(size=(len(hidden), 64)) * 1e4
    sel = []
    for g in (gt, gt2):
        sim = ScanSimulator(g)
        res = run_loop(sim, _recon_linear, strategy, init, budget_lines=8, rounds=1, rng=np.random.default_rng(1))
        sel.append(res.history[0]["rows_added"])
        assert sim.lines_revealed == len(init) + 8                # budget respected exactly
    assert sel[0] == sel[1]


def test_planner_input_has_no_ground_truth_field():
    assert set(PlannerInput.__dataclass_fields__) == {"measured", "measured_rows", "recon", "std", "prev_recons"}
    assert set(STRATEGIES) >= {"random", "regular", "uncertainty", "uncertainty_structure", "temporal"}


def test_lattice_metrics_on_synthetic_stem():
    from gapsense.data.synthetic_stem import synth_stem
    img, meta = synth_stem(256, rng=3, noise=False)
    lm = lattice_metrics(img, img)
    assert lm["lattice_spacing_err_pct"] == 0 and lm["lattice_angle_err_deg"] == 0


def test_catalog_split_is_by_sequence():
    cat_path = ROOT / "data" / "catalog.csv"
    if not cat_path.exists():
        pytest.skip("run experiments/prepare_data.py first")
    import pandas as pd
    cat = pd.read_csv(cat_path)
    assert (cat.groupby("sequence").split.nunique() == 1).all()
    assert set(cat.split) == {"train", "val", "test"}
