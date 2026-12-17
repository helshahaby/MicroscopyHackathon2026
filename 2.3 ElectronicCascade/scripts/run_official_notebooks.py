"""Execute the organisers' notebooks 00-02 unchanged except: the Colab `!pip install` line is dropped (the kit is
installed locally) and the local dataset snapshot is used. Executed copies -> notebooks/official_runs/.

    python scripts/run_official_notebooks.py
"""
import os, sys
from pathlib import Path
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "ext" / "cascade-hunters" / "notebooks"
OUT = ROOT / "notebooks" / "official_runs"
os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ROOT / "data" / "cascade-hunters"))
OUT.mkdir(parents=True, exist_ok=True)
for name in sys.argv[1:] or ["00_quickstart", "01_pseudo_experiments", "02_baseline"]:
    nb = nbformat.read(SRC / f"{name}.ipynb", 4)
    for c in nb.cells:
        if c.cell_type == "code":
            c.source = "\n".join(l for l in c.source.splitlines() if not l.lstrip().startswith("!pip"))
    ExecutePreprocessor(timeout=1800, kernel_name="cascade-ai").preprocess(nb, {"metadata": {"path": str(OUT)}})
    nbformat.write(nb, OUT / f"{name}.executed.ipynb")
    outs = [o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "stream"]
    print(f"{name}: OK", ("\n" + outs[-1][-600:]) if outs else "")
