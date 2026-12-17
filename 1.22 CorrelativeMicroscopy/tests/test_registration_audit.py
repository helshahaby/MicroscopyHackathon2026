"""Synthetic ground-truth tests for the registration audit (accuracy measured independently of the dataset)."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion.loaders import Channel
from src.ingestion.metadata import FrameGeometry
from src.registration.audit import audit_pair, landmark_check, m_feature, m_intensity, m_multiscale

PX = 0.05


def _scene(seed=0, n=900):
    r = np.random.default_rng(seed)
    base = ndi.gaussian_filter(r.normal(size=(n, n)), 3)
    yy, xx = np.indices((n, n))
    for _ in range(40):                      # blobs → landmarks
        cy, cx, rad = r.integers(50, n - 50), r.integers(50, n - 50), r.integers(4, 12)
        base -= 2.5 * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * rad ** 2))
    return base


def _channels(dx_um, dy_um, scale=1.0, rot_deg=0.0, transform_contrast=None, noise=0.05, seed=0):
    """Reference = central 400×400 px of the scene at x0=y0=0.  Moving = 300×300 px whose *stage metadata* is
    wrong by (dx, dy): true moving content at world p is labelled p + (dx, dy) (convention: offset = moving − ref)."""
    S = _scene(seed)
    big = FrameGeometry(-10, -10 + 899 * PX, -10, -10 + 899 * PX, 900, 900)
    ref_g = FrameGeometry(0, 399 * PX, 0, 399 * PX, 400, 400)
    from src.registration.core import resample_to_frame, similarity_matrix
    ref = resample_to_frame(S, big, ref_g)
    mg_true = FrameGeometry(3, 3 + 299 * PX * scale, 4, 4 + 299 * PX * scale, 300, 300)
    T = similarity_matrix(1.0, rot_deg, 0, 0, (3 + 7.5 * scale, 4 + 7.5 * scale))
    mov = resample_to_frame(S, big, mg_true, transform=T)
    if transform_contrast:
        mov = transform_contrast(mov)
    r = np.random.default_rng(seed + 1)
    mov = mov + r.normal(0, noise, mov.shape)
    # stage metadata: shifted by (dx, dy) and with the *nominal* (unscaled) pixel size
    mg_meta = FrameGeometry(3 + dx_um, 3 + dx_um + 299 * PX, 4 + dy_um, 4 + dy_um + 299 * PX, 300, 300)
    return (Channel("ref", ref.astype(np.float32), ref_g, "a.u.", "test", "synthetic"),
            Channel("mov", mov.astype(np.float32), mg_meta, "a.u.", "test", "synthetic"))


def test_intensity_recovers_known_translation_subpixel():
    ref, mov = _channels(1.37, -0.82)
    m, _ = m_intensity(ref, mov, PX, "highpass", 1.0)
    assert m.status == "ok"
    assert m.offset_um == pytest.approx((1.37, -0.82), abs=0.5 * PX)


def test_multiscale_agrees_with_single_scale():
    ref, mov = _channels(2.1, 1.3)
    m = m_multiscale(ref, mov, PX, "highpass", 1.0)
    assert m.status == "ok" and m.offset_um == pytest.approx((2.1, 1.3), abs=PX)


def test_feature_method_recovers_scale_and_rotation():
    ref, mov = _channels(0.8, -0.4, scale=1.02, rot_deg=1.5)
    m = m_feature(ref, mov, PX, "highpass", 1.0)
    assert m.status == "ok"
    assert m.metrics["scale_relative_to_metadata"] == pytest.approx(1.02, abs=0.01)
    assert abs(m.rotation_deg) == pytest.approx(1.5, abs=0.3)


def test_landmarks_confirm_correct_and_flag_wrong_offset():
    ref, mov = _channels(1.0, 0.5)
    good = landmark_check(ref, mov, (1.0, 0.5), PX)
    assert good["status"] == "ok" and good["match_significant"] and good["rms_residual_um"] < 0.15
    bad = landmark_check(ref, mov, (2.5, 0.5), PX)
    assert bad["status"] != "ok" or not bad["match_significant"] or bad["rms_residual_um"] > good["rms_residual_um"] + 0.2


def test_audit_accepts_clean_pair():
    ref, mov = _channels(1.2, -0.6)
    A = audit_pair("synthetic", "clean", ref, mov, px=PX, hp=1.0)
    assert A.decision == "ACCEPTED"
    assert np.hypot(A.consensus_offset_um[0] - 1.2, A.consensus_offset_um[1] + 0.6) < 2 * PX


def test_audit_handles_inverted_multimodal_contrast():
    ref, mov = _channels(0.9, 0.3, transform_contrast=lambda a: -np.tanh(a))   # nonlinear, inverted contrast
    A = audit_pair("synthetic", "inverted", ref, mov, px=PX, hp=1.0)
    assert A.decision in ("ACCEPTED", "ACCEPTED_WITH_LIMITATIONS")
    assert np.hypot(A.consensus_offset_um[0] - 0.9, A.consensus_offset_um[1] - 0.3) < 2 * PX


def test_audit_rejects_unrelated_images_and_attempts_recovery():
    ref, _ = _channels(0, 0, seed=0)
    _, mov = _channels(0.7, 0.2, seed=7)        # different scene: no true correspondence
    A = audit_pair("synthetic", "unrelated", ref, mov, px=PX, hp=1.0, search=3.0)
    assert A.decision == "REJECTED"
    assert len(A.recovery_attempts) >= 4 and A.recommended_recovery_action
