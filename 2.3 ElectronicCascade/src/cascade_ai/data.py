"""Paths and data access. Wraps the official loaders of `cascade_hunters` (unchanged)."""
import os
from functools import lru_cache
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LOCAL_DATA = ROOT / "data" / "cascade-hunters"


def setup_data():
    """Point cascade_hunters at the local snapshot (data/cascade-hunters) if present; otherwise it downloads."""
    if "CASCADE_HUNTERS_DATA" not in os.environ and LOCAL_DATA.exists():
        os.environ["CASCADE_HUNTERS_DATA"] = str(LOCAL_DATA)
    import cascade_hunters as ch
    return ch.data_dir()


@lru_cache(None)
def theory_table():
    """List of dicts (name, theta, eps, w0w1, nu_max, ...) in a fixed order: the class index of every model."""
    setup_data()
    import cascade_hunters as ch
    return sorted(ch.theory_index(), key=lambda r: (r["w0w1"], r["theta"], r["eps"]))


def theory_names():
    return [r["name"] for r in theory_table()]


def labels_array():
    """(86, 3) array of (theta, eps, w0w1) in class order."""
    return np.array([[r["theta"], r["eps"], r["w0w1"]] for r in theory_table()])


@lru_cache(None)
def load_theory(name):
    setup_data()
    import cascade_hunters as ch
    return ch.load_theory(name)
