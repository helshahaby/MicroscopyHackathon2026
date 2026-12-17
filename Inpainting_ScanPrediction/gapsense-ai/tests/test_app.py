"""Smoke-test every dashboard page headlessly (streamlit.testing). Needs the catalog; model-dependent
pages are skipped if no ensemble has been trained yet."""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
st_testing = pytest.importorskip("streamlit.testing.v1")

PAGES = ["Home.py", "pages/1_Dataset_Explorer.py", "pages/2_Masking_Laboratory.py",
         "pages/3_Reconstruction_Studio.py", "pages/4_Autonomous_Scan_Planner.py",
         "pages/5_Benchmark_Laboratory.py", "pages/6_Scientific_Report.py"]


@pytest.mark.parametrize("page", PAGES)
def test_page_runs(page):
    if not (ROOT / "data" / "catalog.csv").exists():
        pytest.skip("no catalog")
    if page.startswith("pages/3") or page.startswith("pages/4"):
        pytest.importorskip("torch")
    at = st_testing.AppTest.from_file(str(APP / page), default_timeout=600)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
