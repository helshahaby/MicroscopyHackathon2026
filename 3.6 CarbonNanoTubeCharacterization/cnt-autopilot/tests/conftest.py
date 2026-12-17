import os, sys
from pathlib import Path
import pytest
os.environ.setdefault("TEM_GPU", "0")
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.parent / "ext" / "tem_cnt_data"

def pytest_collection_modifyitems(config, items):
    if not DATA.exists():
        skip = pytest.mark.skip(reason="tem_cnt_data not checked out next to the project (../ext/tem_cnt_data)")
        for it in items:
            if "needs_data" in it.keywords: it.add_marker(skip)
