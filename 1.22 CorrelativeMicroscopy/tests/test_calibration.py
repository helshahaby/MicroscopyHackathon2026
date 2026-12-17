"""Synthetic tests of the information-gain calibration framework (known generative model)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.recommendations.calibration import assemble, crossvalidate, gain


def _features(n, informative=True, seed=0, hetero=True):
    r = np.random.default_rng(seed)
    F = []
    for i in range(n):
        x1, x2 = r.normal(), r.normal()
        sd = 0.02 * (1 + 2 * abs(x1)) if hetero else 0.03
        y = (0.05 * x1 - 0.02 * x2 if informative else 0.0) + r.normal(0, sd)
        F.append({"feature_id": f"S-{i}", "field": "f", "centroid_x_um": float(r.uniform(0, 100)), "centroid_y_um": 0.0,
                  "area_um2": float(np.exp(r.normal())), "afm": {"status": "measured", "height_difference_um": float(y),
                                                                  "height_difference_total_uncertainty_um": 0.005},
                  "contrasts": {"a": {"status": "measured", "difference": float(x1 if informative else r.normal())},
                                "b": {"status": "measured", "difference": float(x2 if informative else r.normal())}}})
    return F


def test_gain_definition():
    assert gain(0.0, 1.0) == 0.0
    assert gain(3.0, 1.0) == pytest.approx(1.0)       # ½·log2(1+3) = 1 bit


def test_calibrated_model_is_detected_as_calibrated():
    D = assemble(_features(400), "T", ["a", "b"], "synthetic")
    cv = crossvalidate(D)
    assert cv["status"] == "evaluable"
    assert cv["calibration"]["coverage_95"] == pytest.approx(0.954, abs=0.05)
    assert cv["calibration"]["coverage_68"] == pytest.approx(0.683, abs=0.08)
    assert cv["ranking"]["spearman"] > 0.15                # heteroscedastic σ → rankable gain


def test_uninformative_predictors_show_no_ranking_skill():
    D = assemble(_features(400, informative=False, hetero=False), "T", ["a", "b"], "synthetic")
    cv = crossvalidate(D)
    lo, hi = cv["ranking"]["spearman_ci95"]
    assert lo < 0.0 < hi or abs(cv["ranking"]["spearman"]) < 0.15


def test_small_sample_is_not_statistically_supported():
    D = assemble(_features(10), "T", ["a", "b"], "synthetic")
    assert crossvalidate(D)["status"] == "not statistically supported"


def test_hidden_modality_derived_features_are_excluded():
    F = _features(20)
    F[0]["feature_id"] = "BR-PH-001"
    for f in F:
        f["contrasts"]["eds_Cu_fraction_L"] = {"status": "measured", "difference": 0.01, "difference_se": 0.002}
        f["eds_resolution_status"] = "resolved"
    D = assemble(F, "C", ["a", "b"], "brass")
    assert D["excluded"]["derived_from_hidden_modality"] == 1 and "BR-PH-001" not in D["ids"]
