"""Calibration utilities (torch-free)."""
from __future__ import annotations

import numpy as np


def fit_scale(abs_err, std, target=0.90):
    """Scalar s such that P(|e| <= Z(target) * s * std) = target on the given (validation) pixels."""
    from scipy.stats import norm
    z = norm.ppf(0.5 + target / 2)
    r = abs_err / np.maximum(std, 1e-12)
    return float(np.quantile(r, target) / z)


def coverage_curve(abs_err, std, levels=np.linspace(0.05, 0.95, 19)):
    """Empirical coverage of central Gaussian intervals at each nominal level (reliability diagram)."""
    from scipy.stats import norm
    z = norm.ppf(0.5 + levels / 2)
    r = abs_err / np.maximum(std, 1e-12)
    emp = np.array([(r <= zz).mean() for zz in z])
    width = np.array([2 * zz * np.mean(std) for zz in z])
    return levels, emp, width
