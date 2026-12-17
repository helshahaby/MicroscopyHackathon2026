"""Download a fresh snapshot of the dataset (test set of 15 Dec 2026) into data/cascade-hunters and print its revision.

    python scripts/download_data.py
"""
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
REPO = "omniscale-ai/cascade-hunters"
info = HfApi().dataset_info(REPO)
print(f"dataset revision {info.sha} (last modified {info.last_modified})")
p = snapshot_download(REPO, repo_type="dataset", revision=info.sha, local_dir=ROOT / "data" / "cascade-hunters")
(ROOT / "data" / "REVISION").write_text(f"{info.sha}\n{info.last_modified}\n")
n = len(list((Path(p) / "pseudo" / "test").glob("pe_*")))
print(f"-> {p}; {n} test pseudo-experiments")
