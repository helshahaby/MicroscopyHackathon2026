"""The agent runtime must never touch ground truth: static import check + runtime check of the controller."""
import ast
from pathlib import Path
import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "cnt_autopilot"
RUNTIME = ["simulator", "vision", "diameter", "bayesian", "active_learning", "stopping", "data"]
FORBIDDEN = ("cnt_autopilot.evaluation", "tomllib")

def test_runtime_modules_do_not_import_truth():
    bad = []
    for pkg in RUNTIME:
        for f in (SRC / pkg).rglob("*.py"):
            for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
                mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
                for m in mods:
                    if m.startswith(FORBIDDEN):
                        # bayesian/prior.fit_library is the offline library builder: it imports truth lazily, inside the function
                        bad.append(f"{f.relative_to(SRC)} imports {m}")
    allowed = {"bayesian\\prior.py imports cnt_autopilot.evaluation.truth", "bayesian/prior.py imports cnt_autopilot.evaluation.truth"}
    assert not [b for b in bad if b not in allowed], bad

def test_runtime_never_reads_sample_body():
    txt = (SRC / "data" / "samples.py").read_text()
    assert "readline()" in txt  # list_samples reads only the first line
    for pkg in RUNTIME:
        for f in (SRC / pkg).rglob("*.py"):
            if f.name in ("controller.py", "samples.py"):  # the controller hands it to temtwin; samples.py defines it
                continue
            assert "_for_simulator" not in f.read_text(encoding="utf-8"), f

@pytest.mark.sim
def test_controller_exposes_no_truth():
    from cnt_autopilot.data.samples import get_sample
    from cnt_autopilot.simulator.controller import TEMController
    c = TEMController(get_sample("train", "S4"), n=64)
    assert not any("truth" in k.lower() and getattr(c, k) is not None for k in vars(c))
    with pytest.raises(RuntimeError):
        c._take_truth()
