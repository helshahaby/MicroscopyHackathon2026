"""Measurement model per imaging setting, learned offline on training samples (held-out by synthesis):

* detection probability of a visible tube vs its diameter: logistic in ln d (models/detection.json);
* measurement noise: sd(d) = sqrt((a d)^2 + b^2) nm, a relative term plus an absolute floor (models/meas_noise.json),
  fitted to held-out tube residuals (experiments/train_vision.py -> experiments/fit_meas_noise.py).
The agent plans with these (which magnification is worth its time for a tube of a given size) and the population
weights tubes by 1/p_detect.
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

MODELS = Path(__file__).resolve().parents[3] / "models"

_DEFAULT_NOISE = {"survey": {"a": 0.08, "b": 0.6}, "zoom": {"a": 0.04, "b": 0.15}, "zoom_hi": {"a": 0.04, "b": 0.1}}
_DEFAULT_DET = {"survey": {"a": -1.0, "b": 2.0}, "zoom": {"a": 1.0, "b": 2.0}, "zoom_hi": {"a": 1.0, "b": 2.0}}


@lru_cache(maxsize=8)
def _load(name: str, default_json: str) -> dict:
    p = MODELS / name
    if p.exists():
        return json.loads(p.read_text())
    return json.loads(default_json)


def p_detect(d_nm: float, imaging: str) -> float:
    c = _load("detection.json", json.dumps(_DEFAULT_DET)).get(imaging, _DEFAULT_DET["zoom"])
    z = c["a"] + c["b"] * math.log(max(d_nm, 0.3))
    return 1.0 / (1.0 + math.exp(-z))


def meas_sd(d_nm: float, imaging: str) -> float:
    c = _load("meas_noise.json", json.dumps(_DEFAULT_NOISE)).get(imaging, _DEFAULT_NOISE["zoom"])
    return math.hypot(c["a"] * d_nm, c["b"])


def rel_sd(d_nm: float, imaging: str) -> float:
    return meas_sd(d_nm, imaging) / max(d_nm, 0.3)


def survey_min_d() -> float:
    """Below this survey diameter (nm) a detection is not diameter evidence: thin-tube bundles image as one wide
    tube at 20 kx (training CV: +2.2-3.4 nm bias), so such tubes are zoom candidates only."""
    return float(_load("meas_noise.json", json.dumps(_DEFAULT_NOISE)).get("survey", {}).get("min_d_evidence_nm", 6.0))
