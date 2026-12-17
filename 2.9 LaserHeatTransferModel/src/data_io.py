"""Loading of the verified starter-package files.

Raw files live in ``data/raw`` and are never modified. Every experimental value used
by the model is read from these files at run time (no copies of measured numbers are
hard-coded in the model code).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW = PROJECT_ROOT / "data" / "raw"
MOVIES = RAW / "movies"
OUTPUTS = PROJECT_ROOT / "outputs"

FILES = {
    "metadata": RAW / "published-exposure-metadata.csv",
    "frame_map": RAW / "movie-frame-pulse-map.csv",
    "schedule": RAW / "figure-s5-pulse-schedule.csv",
    "cw_eels": RAW / "figure-s10-cw-mose2-eels.csv",
    "start_here": RAW / "start-here.html",
}

MOVIE_FILES = {
    "S1": MOVIES / "movie_S1_graphene_nn1c00571_si_002.mp4",
    "S2": MOVIES / "movie_S2_MoSe2_nn1c00571_si_003.mp4",
}

# Download locations given in start-here.html (figshare, CC BY-NC 4.0).
MOVIE_URLS = {
    "S1": "https://ndownloader.figshare.com/files/27830016",
    "S2": "https://ndownloader.figshare.com/files/27830019",
}


def load_metadata() -> pd.DataFrame:
    return pd.read_csv(FILES["metadata"])


def metadata_record(record_id: str) -> pd.Series:
    """Return one row (e.g. 'S1-c' graphene, 'S2-c' MoSe2) of the exposure metadata."""
    md = load_metadata()
    row = md.loc[md["record_id"] == record_id]
    if len(row) != 1:
        raise KeyError(f"record {record_id!r} not found exactly once")
    return row.iloc[0]


def load_frame_map() -> pd.DataFrame:
    return pd.read_csv(FILES["frame_map"])


def load_schedule() -> pd.DataFrame:
    return pd.read_csv(FILES["schedule"])


def load_cw_eels() -> pd.DataFrame:
    return pd.read_csv(FILES["cw_eels"])


def frames_at_power(movie_id: str, power_mW: float) -> list[int]:
    """Zero-based frame indices of a movie whose burned-in power label equals ``power_mW``."""
    fm = load_frame_map()
    sel = fm[(fm.movie_id == movie_id) & (fm.power_label_mW.round(3) == round(power_mW, 3))]
    return sorted(sel.frame_index_0_based.astype(int).tolist())


def ensure_movies(download: bool = True) -> dict[str, Path]:
    """Make sure both published movies are present; download them if allowed."""
    MOVIES.mkdir(parents=True, exist_ok=True)
    for key, path in MOVIE_FILES.items():
        if not path.exists():
            if not download:
                raise FileNotFoundError(path)
            import urllib.request

            print(f"downloading movie {key} -> {path.name}")
            urllib.request.urlretrieve(MOVIE_URLS[key], path)
    return dict(MOVIE_FILES)
