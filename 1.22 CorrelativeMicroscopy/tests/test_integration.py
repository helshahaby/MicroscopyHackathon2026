"""Integration tests on the real dataset and saved outputs (skipped if absent)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RAW = ROOT / "data" / "raw"
OUT = ROOT / "outputs"
MATS = ["brass", "polymer", "superconducting_wire"]

needs_data = pytest.mark.skipif(not RAW.exists(), reason="dataset not extracted")
needs_out = pytest.mark.skipif(not (OUT / "brass" / "summary.json").exists(), reason="run `python run.py --all` first")


@needs_data
@pytest.mark.parametrize("m", MATS)
def test_loaders_read_real_files_read_only(m):
    from src.ingestion.loaders import load_sample
    s = load_sample(m)
    assert s.fields
    for f in s.fields.values():
        for c in f.channels.values():
            assert not c.data.flags.writeable            # sources can never be modified downstream
            assert c.geometry is not None
            assert c.finite_fraction > 0.3


@needs_data
def test_brass_metadata_values():
    from src.ingestion.loaders import load_brass
    s = load_brass()
    g = s.fields["main"].get("se").geometry
    assert g.width_um == pytest.approx(27.869, abs=1e-3) and g.nx == 1000
    a = s.fields["main"].get("afm_trace").geometry
    assert a.pixel_x_um == pytest.approx(24.0128 / 499, rel=1e-4)
    az = {c["name"]: c["parameters"] for c in s.provider_metadata["bsd_pipeline"]}["Shape From Shading Height"]
    assert az["NE Channel Azimuth"] == 225


@needs_data
def test_brass_eds_energy_calibration():
    from src.ingestion.loaders import load_brass
    from src.multimodal import eds
    c = load_brass().fields["main"].eds_cube
    chk = eds.verify_calibration(np.asarray(c.counts).sum((0, 1)), c.energy_eV, ["Cu_Ka", "Zn_Ka", "Cu_La"])
    assert all(x["status"] == "ok" for x in chk)


@needs_out
@pytest.mark.parametrize("m", MATS)
def test_outputs_consistent(m):
    S = json.load(open(OUT / m / "summary.json", encoding="utf-8"))
    F = json.load(open(OUT / m / "features.json", encoding="utf-8"))
    df = pd.read_csv(OUT / m / "features.csv")
    R = json.load(open(OUT / m / "recommendations.json", encoding="utf-8"))
    assert len(F) == len(df) == S["n_features_total"] == len(R)
    assert len({f["feature_id"] for f in F}) == len(F)               # unique IDs
    assert all(0 <= r["priority_score"] <= 1 for r in R)
    assert [r["rank"] for r in R] == list(range(1, len(R) + 1))
    for f in F:
        assert f["area_um2"] > 0 and np.isfinite(f["centroid_x_um"])
        if f["afm"]["status"] != "measured":
            assert "height_difference_um" not in f["afm"]             # unavailable is never imputed
        assert set(f["interpretation"]["hypotheses"]) == {"compositional_only", "topographic_only", "mixed", "no_significant_contrast"}
    for k in ("registration.json", "uncertainty.json", "processing_parameters.json", "software_versions.json", "arrays.npz"):
        assert (OUT / m / k).exists()


@needs_out
def test_failed_registrations_are_reported_not_hidden():
    R = json.load(open(OUT / "polymer" / "registration.json", encoding="utf-8"))
    assert any(v["status"] == "failed" for v in R["results"].values())


@needs_out
def test_demo1_validation_is_out_of_fold():
    d = json.load(open(OUT / "brass" / "demo1_bsd_vs_afm_main.json", encoding="utf-8"))
    gp = next(x for x in d["folds"] if x["model"] == "geometry_prior")
    assert len(gp["folds"]) == 2 and gp["pooled_out_of_fold"]["gx"]["n"] > 1000
