"""Unit tests of the scientific calculations on synthetic data with known ground truth."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ingestion.metadata import FrameGeometry, geometry_from_sidecar
from src.registration.core import masked_ncc, peak_statistics, resample_to_frame, translation_matrix
from src.multimodal import bsd, eds, afm
from src.multimodal.interpretation import channel_llr, interpret
from src.recommendations.engine import eig_binary, accuracy_from_dprime
from src.detection.segmentation import sparse_count_hotspots, detect_blobs


def rng(seed=0):
    return np.random.default_rng(seed)


# ------------------------------------------------------------------ metadata
def test_geometry_schemas():
    g = geometry_from_sidecar({"frame_info": {"xStart": 0, "xEnd": 9.9, "yStart": 5, "yEnd": 14.9}}, (100, 100))
    assert g.pixel_x_um == pytest.approx(0.1) and g.height_um == pytest.approx(9.9)
    g2 = geometry_from_sidecar({"source_frame_info": {"xStart": 1, "xEnd": 2, "yStart": 1, "yEnd": 2}}, (11, 11))
    assert g2.pixel_x_um == pytest.approx(0.1)
    g3 = geometry_from_sidecar({"scan_width_um": 60, "scan_height_um": 30, "region_origin_x_um": -1, "region_origin_y_um": 2}, (301, 601))
    assert g3.pixel_x_um == pytest.approx(0.1) and g3.pixel_y_um == pytest.approx(0.1)
    assert geometry_from_sidecar({"units": "um"}, (10, 10)) is None          # never guesses


def test_world_pixel_roundtrip():
    g = FrameGeometry(10, 20, -5, 5, 101, 51)
    x, y = g.pixel_to_world(37.5, 12.25)
    c, r = g.world_to_pixel(x, y)
    assert (c, r) == pytest.approx((37.5, 12.25))


# ------------------------------------------------------------------ registration
def test_masked_ncc_recovers_shift_with_partial_overlap():
    img = ndi.gaussian_filter(rng(1).normal(size=(160, 160)), 2)
    fixed = img[20:140, 20:140]
    moving = img[45:125, 10:90]          # moving pixel (0,0) lies on fixed (25, -10)
    f = (fixed - fixed.mean()) / fixed.std()
    m = (moving - moving.mean()) / moving.std()
    ncc, N, org = masked_ncc(f, np.ones_like(f, bool), m, np.ones_like(m, bool), min_overlap=500)
    st = peak_statistics(ncc)
    assert st["k"] - org[0] == 25 and st["l"] - org[1] == -10
    assert st["peak"] > 0.95 and st["z"] > 8


def test_resample_translation():
    src = np.zeros((50, 50))
    src[20, 30] = 1.0
    g = FrameGeometry(0, 49, 0, 49, 50, 50)
    out = resample_to_frame(src, g, g, transform=translation_matrix(5.0, -3.0), order=0)
    r, c = np.unravel_index(np.nanargmax(out), out.shape)
    assert (r, c) == (23, 25)          # ref point p ↔ moving p + (5, -3)


# ------------------------------------------------------------------ BSD / AFM physics
def _surface(n=200, px=0.05):
    yy, xx = np.indices((n, n)) * px
    z = 0.2 * np.exp(-((xx - 5) ** 2 + (yy - 5) ** 2) / 2.0) - 0.1 * np.exp(-((xx - 3) ** 2 + (yy - 7) ** 2) / 0.5)
    return z


def test_frankot_chellappa_reconstructs_surface():
    px = 0.05
    z = _surface(px=px)
    gy, gx = np.gradient(z, px, px)
    h = bsd.frankot_chellappa(gx, gy, px)
    m = np.ones_like(z, bool)
    r = np.corrcoef(bsd.remove_plane(h, m).ravel(), bsd.remove_plane(z, m).ravel())[0, 1]
    assert r > 0.98


def test_empirical_azimuths_and_physical_features():
    """Simulate quadrant signals from a surface with detectors at known compass azimuths."""
    px = 0.05
    z = _surface(px=px)
    gy, gx = np.gradient(z, px, px)
    true_az = {"NE": 225.0, "NW": 45.0, "SE": 315.0, "SW": 135.0}
    q = {}
    for k, psi in true_az.items():
        u = np.array([np.cos(np.radians(psi)), np.sin(np.radians(psi))])
        downhill = np.stack([-gx, gy])              # y-up compass convention
        q[k] = 1.0 + 0.3 * (u[0] * downhill[0] + u[1] * downhill[1]) + rng(2).normal(0, 1e-4, z.shape)
    sig = bsd.quadrant_signals(q)
    az = bsd.empirical_azimuths(sig["relative_excess"], gx, gy, np.ones_like(z, bool))
    for k, psi in true_az.items():
        assert abs(((az[k]["empirical_compass_azimuth_deg"] - psi + 180) % 360) - 180) < 3
    vx, vy = bsd.physical_slope_features(sig["relative_excess"], true_az)
    assert np.corrcoef(vx.ravel(), gx.ravel())[0, 1] > 0.99 and np.corrcoef(vy.ravel(), gy.ravel())[0, 1] > 0.99


def test_metrics_definitions():
    t = np.linspace(0, 1, 1000)
    r = bsd.metrics(t + 0.1, t)
    assert r["mae"] == pytest.approx(0.1) and r["rmse"] == pytest.approx(0.1) and r["pearson"] == pytest.approx(1.0)


def test_afm_height_stats_sine():
    x = np.linspace(0, 20 * np.pi, 2000)
    z = np.tile(np.sin(x) * 0.05, (50, 1))
    s = afm.height_stats(z)
    assert s["Sq"] == pytest.approx(0.05 / math.sqrt(2), rel=1e-2)
    assert s["Sa"] == pytest.approx(0.05 * 2 / math.pi, rel=1e-2)
    assert s["Sz"] == pytest.approx(0.1, rel=1e-2)


def test_trace_retrace_shift_and_noise():
    base = ndi.gaussian_filter(rng(3).normal(size=(120, 400)), 3)
    t = base + rng(4).normal(0, 0.01, base.shape)
    r = ndi.shift(base, (0, -2.0), order=1, mode="nearest") + rng(5).normal(0, 0.01, base.shape)
    rep = afm.trace_retrace_repeatability(t, r, 0.05)
    assert rep["fast_axis_shift_px"] == pytest.approx(2.0, abs=0.3)
    assert rep["single_pass_noise_estimate_um"] == pytest.approx(0.01, rel=0.4)


# ------------------------------------------------------------------ EDS
def _spectrum(e, peaks, bg=50.0, fwhm_mn=125.0, seed=0):
    y = np.full_like(e, bg)
    for E, A in peaks:
        s = eds._fwhm_with(E, fwhm_mn) / 2.3548
        y += A * np.exp(-0.5 * ((e - E) / s) ** 2) / (s * np.sqrt(2 * np.pi)) * (e[1] - e[0])
    return rng(seed).poisson(y).astype(float)


def test_peak_fit_recovers_overlapping_areas():
    e = np.arange(2048) * 10.0
    y = _spectrum(e, [(8048, 60000), (8905, 8000), (8639, 30000), (9572, 4000)])
    fw, _ = eds.fit_resolution(y, e, *eds.K_GROUP)
    assert 110 <= fw <= 140
    res = eds.fit_lines(y, e, *eds.K_GROUP, fw)
    assert res["Cu_Ka"][0] == pytest.approx(60000, rel=0.03)
    assert res["Zn_Ka"][0] == pytest.approx(30000, rel=0.03)


def test_fraction_error_propagation_matches_monte_carlo():
    a, b = 1000.0, 500.0
    f, sf = eds.fraction_with_error(a, np.sqrt(a), b, np.sqrt(b))
    sim = rng(6).poisson(a, 20000) / (rng(6).poisson(a, 20000) * 0 + rng(6).poisson(a, 20000) + rng(7).poisson(b, 20000))
    A = rng(8).poisson(a, 20000); B = rng(9).poisson(b, 20000)
    assert sf == pytest.approx((A / (A + B)).std(), rel=0.08)
    assert f == pytest.approx(2 / 3)


def test_calibration_check_and_correction():
    e = np.arange(2048) * 10.0
    y = _spectrum(e, [(930 - 10, 80000), (8048 - 10, 60000), (8639 - 10, 30000)])
    chk = eds.verify_calibration(y, e, ["Cu_La", "Cu_Ka", "Zn_Ka"])
    cal = eds.calibration_correction(chk)
    assert cal["offset_eV"] + (cal["gain"] - 1) * 8000 == pytest.approx(10, abs=4)


# ------------------------------------------------------------------ detection
def test_sparse_hotspots_no_false_positives_and_detects_cluster():
    a = (rng(10).random((400, 400)) < 0.04).astype(float)
    lab, st = sparse_count_hotspots(a, 9)
    assert st["n_hotspots"] == 0
    a[100:110, 200:210] = 1.0
    lab, st = sparse_count_hotspots(a, 9)
    assert st["n_hotspots"] >= 1 and lab[105, 205] > 0


def test_detect_blobs_finds_dark_disk():
    img = rng(11).normal(1.0, 0.01, (200, 200))
    yy, xx = np.indices(img.shape)
    img[(yy - 100) ** 2 + (xx - 60) ** 2 < 100] -= 0.2
    lab, z = detect_blobs(img, "dark", 5, 40, 1, 20)
    assert lab.max() == 1 and lab[100, 60] == 1


# ------------------------------------------------------------------ interpretation & recommendations
def _meas(contrasts, material="brass", eq=2.0):
    return {"feature_id": "T-1", "material": material, "feature_type": "dark small blob", "candidate_interpretation": "x",
            "centroid_x_um": 0, "centroid_y_um": 0, "area_um2": 3.0, "equivalent_diameter_um": eq, "aspect_ratio": 1,
            "circularity": 0.9, "contrasts": contrasts, "afm": {"status": "unavailable"}, "eds_resolution_status": "resolved"}


def test_missing_channel_is_not_contradiction():
    assert channel_llr({"status": "not_in_field"}, 1.0)[0] == 0.0
    it = interpret(_meas({"afm_trace": {"status": "measured", "z": 20.0, "difference": 0.1}}))
    assert it["conflicts"] == [] and it["p_T"] > 0.9 and abs(it["llr_C"]) < 1e-12


def test_ratio_channel_positive_only_and_conflict_detection():
    m = _meas({"eds_Cu_fraction_L": {"status": "measured", "z": 0.1, "difference": 0.0},
               "bsd_composition": {"status": "measured", "z": 30.0, "difference": 1.0},
               "eds_CuZn_Ka_sum": {"status": "measured", "z": 0.2, "difference": 0.0}})
    it = interpret(m)
    led = {e["channel"]: e for e in it["evidence"]["C"]}
    assert led["eds_Cu_fraction_L"]["llr"] == 0.0           # unchanged ratio ≠ evidence against
    assert led["eds_CuZn_Ka_sum"]["llr"] < 0                 # absolute intensity can contradict
    assert any(c["supports"] == "bsd_composition" and c["contradicts"] == "eds_CuZn_Ka_sum" for c in it["conflicts"])


def test_eig_bounds():
    assert eig_binary(0.5, 0.5) == pytest.approx(0.0, abs=1e-12)
    assert eig_binary(0.5, 1.0 - 1e-12) == pytest.approx(1.0, abs=1e-6)
    assert eig_binary(0.99, 0.9) < eig_binary(0.5, 0.9)
    assert accuracy_from_dprime(0) == pytest.approx(0.5)
