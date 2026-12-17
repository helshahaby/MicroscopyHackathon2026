"""Build and execute notebooks/results_overview.ipynb from the saved artefacts (run after scripts/run_all.py)."""
import os
from pathlib import Path
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CASCADE_HUNTERS_DATA", str(ROOT / "data" / "cascade-hunters"))
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("# Cascade Hunters: results overview\nAll numbers below are read from `outputs/`; every one is produced by a script in "
       "`scripts/` (see README). Scores use the official `cascade_hunters.score`."),
    code("import json, sys, numpy as np, pandas as pd, matplotlib.pyplot as plt\nfrom pathlib import Path\n"
         "ROOT = Path.cwd().parent; sys.path.insert(0, str(ROOT / 'src'))\nO = ROOT / 'outputs'\n"
         "from cascade_ai.data import setup_data; setup_data()\nimport cascade_hunters as ch"),
    md("## Task 2: baseline vs calibration-aware matcher (near-hit rate per level)"),
    code("S = json.loads((O/'ensemble_summary.json').read_text()); B = json.loads((O/'baseline_scores.json').read_text())\n"
         "rows = []\nfor s in ('val','holdout','dev'):\n"
         "    rows.append(dict(set=s, model='baseline', **{l: B[s][l] for l in ('easy','medium','hard')}, overall=B[s]['overall']))\n"
         "    sc = S['sets'][s]['score']\n"
         "    rows.append(dict(set=s, model='matcher+ET (final)', **{l: sc[l]['near'] for l in ('easy','medium','hard')}, overall=sc['overall']))\n"
         "pd.DataFrame(rows).round(3)"),
    code("from cascade_hunters.score import score, report\nimport csv\n"
         "sub = {r['id']: r for r in csv.DictReader(open(ROOT/'submissions'/'cascade_ai_dev.csv'))}\nprint(report(score(sub, ch.dev_answers())))"),
    md("## ML model zoo (trained on synthetic items, evaluated with the official scorer)"),
    code("ML = json.loads((O/'ml_results.json').read_text())\n"
         "pd.DataFrame({m: dict(cv_mae_theta=v['cv_mae_theta'], cv_mae_eps=v['cv_mae_eps'], **{f'{s}_overall': v[s]['overall'] for s in ('val','holdout','dev')}, "
         "holdout_acc_w=v['holdout']['acc_w']) for m, v in ML.items()}).T.round(4)"),
    md("## Robustness beyond the documented levels (distortions x3)"),
    code("pd.DataFrame(json.loads((O/'stress_test.json').read_text())).T"),
    md("## Test submission"),
    code("sub = pd.read_csv(ROOT/'submissions'/'cascade_ai_test.csv'); print(sub.shape, sub.id.is_unique); sub.describe().round(3)"),
    code("P = json.loads((O/'predictions_test.json').read_text())\n"
         "print('ambiguous:', sum(v['ambiguous'] for v in P.values()), ' OOD:', [k for k, v in P.items() if v['ood']])\n"
         "pd.Series([v['cascade'] for v in P.values()]).value_counts().head(10)"),
    md("## Tasks 1 and 3: real experiments (blind fits; measured twist angle shown only for comparison)"),
    code("R = json.loads((O/'real'/'real_fits.json').read_text())\n"
         "pd.DataFrame([dict(sample=k, best=v['best']['name'], r=v['best']['score'], theta=v['estimate']['theta'], theta_sigma=v['estimate']['theta_sigma'], "
         "eps=v['estimate']['eps'], eps_sigma=v['estimate']['eps_sigma'], w0w1=v['estimate']['w0w1'], measured=v['measured_twist_deg']) for k, v in R.items()]).round(3)"),
    code("from IPython.display import Image, display\nfor f in ('oh2021_fig1c', 'wong2020_fig1c_low_res', 'choi2021natphys_fig4a'):\n    display(Image(str(O/'real'/f'{f}.png')))"),
    md("## Solver bias: IPT vs QMC pinned windows (organisers' feature definitions)"),
    code("SB = json.loads((O/'real'/'solver_bias.json').read_text()); print(json.dumps(SB['summary'], indent=1))\ndisplay(Image(str(O/'figures'/'solver_bias.png')))"),
    md("## Stretch goal: a new IPT cascade beyond the grid edge"),
    code("p = O/'solver'/'beyond_grid.json'\nprint(p.read_text() if p.exists() else 'run scripts/beyond_grid.py')"),
]
nb = nbf.v4.new_notebook(cells=cells, metadata=dict(kernelspec=dict(name="cascade-ai", display_name="Python (cascade-ai)", language="python")))
ExecutePreprocessor(timeout=600, kernel_name="cascade-ai").preprocess(nb, {"metadata": {"path": str(ROOT / "notebooks")}})
nbf.write(nb, ROOT / "notebooks" / "results_overview.ipynb")
print("notebooks/results_overview.ipynb written and executed")
