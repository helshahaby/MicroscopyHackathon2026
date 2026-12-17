"""Builds notebooks/pulse_width_thermal_model.ipynb (run: python notebooks/build_notebook.py [--execute])."""
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent
nb = nbf.v4.new_notebook()
md = lambda s: nbf.v4.new_markdown_cell(s)
code = lambda s: nbf.v4.new_code_cell(s)

nb.cells = [
    md("""# Challenge 2.9 — How does pulse width change laser heating in a TEM?

Is a **300 µs** pulse at **9.2 mW** worth testing on WSe$_x$/MoSe$_2$, compared with the published 10 ms pulses on graphene and MoSe$_2$?

This notebook walks through the analysis step by step and then runs the full pipeline (`run_analysis.py`).
Change the inputs in the **Adjustable inputs** cell and *Run All*.

Provenance labels used throughout: **dataset** (starter package), **benchmark** (published 17 K/mW), **literature**, **assumption**, **calibrated**, **derived**."""),
    code("""import sys, json, math
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image, display, Markdown
from src import data_io, parameters as prm, laser_profile as lp, thermal_model as tm
from src import radial_model as rm, validation as val, movie_analysis as ma
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 90)"""),
    md("## 1. Adjustable inputs"),
    code("""POWER_mW = None          # None -> reported 9.2 mW from metadata rows S1-c / S2-c
LONG_PULSE_ms = None     # None -> published 10 ms
SHORT_PULSE_us = 300.0   # hypothetical shorter pulse (Case 3)
N_MC = 20000             # Monte Carlo samples"""),
    md("## 2. Dataset inventory"),
    code("""for k, p in data_io.FILES.items():
    print(f"{k:11s} {p.relative_to(ROOT)}  ({p.stat().st_size/1024:.1f} kB)")
for k, p in data_io.ensure_movies().items():
    print(f"movie {k:5s} {p.relative_to(ROOT)}  ({p.stat().st_size/1e6:.1f} MB)")
md_ = data_io.load_metadata().set_index("record_id")
md_.loc[["S1-c", "S2-c"]].T.head(31)"""),
    code("""print("9.2 mW frames  S1:", data_io.frames_at_power("S1", 9.2), " S2:", data_io.frames_at_power("S2", 9.2))
display(data_io.load_schedule().query("approx_laser_power_mW == 9.2"))
data_io.load_cw_eels()[["reported_laser_power_mW", "approx_exciton_A_peak_eV", "mount_temperature_K", "sample"]]"""),
    md("""**Missing from the dataset** (handled explicitly, never invented): specimen-plane power, measured temperatures,
image pixel size (taken from the burned-in scale bars instead), precursor thickness, heat capacity / thermal time constant,
hole-lattice symmetry, and any thermal calibration for graphene."""),
    md("## 3. Parameters and provenance"),
    code("prm.parameter_table()[['key','name','central','low','high','unit','kind','source']]"),
    md("""## 4. Absorbed power

$I(x,y)=\\frac{2P}{\\pi w_x w_y}\\exp\\left(-\\frac{2x^2}{w_x^2}-\\frac{2y^2}{w_y^2}\\right)$, integrated over an elliptical ROI;
sequential layer absorption $A=1-\\prod_i(1-A_i)$."""),
    code("""D = prm.dataset_parameters(); geo = tm.geometry_from_dataset(D)
f = tm.roi_fractions(geo); print({k: round(v, 4) for k, v in f.items()})
P = (POWER_mW or D["P_inc"].central) * 1e-3
for sub, A_s in (("graphene", D["A_graphene"].central), ("MoSe2", D["A_MoSe2"].central)):
    A_fp = lp.stack_absorptance(A_s, D["A_precursor"].central, D["A_grid"].central, geo.web_frac)
    A_h = lp.sequential_absorptance(D["A_precursor"].central, A_s)
    print(f"{sub:8s} A_stack={A_fp:.4f}  P_abs(footprint)={P*f['footprint']*A_fp*1e3:.3f} mW  "
          f"P_abs(one hole)={P*f['hole']*A_h*1e3:.3f} mW   (incident {P*1e3:g} mW)")"""),
    md("## 5. Validation: zero power, CW reference, energy, numerics"),
    code("""checks = val.run_all_checks(raise_on_fail=True)
pd.DataFrame([{"check": k, "passed": v["passed"]} for k, v in checks.items() if not k.startswith("_")])"""),
    code("""fit = checks["_summary"]["cw_fit"]
{k: fit[k] for k in ("slope_meV_per_mW", "slope_stderr", "r2", "implied_dEdT_meV_per_K", "dEdT_literature_range",
                     "R_cw_low", "R_cw_high")} | {k: checks["cw_calibration"][k] for k in
                     ("fitted_quantity", "G_bare_W_per_K", "k_MoSe2_implied_if_hole_limited_W_per_mK")}"""),
    md("""## 6. What the CW data cannot tell us: the time constant

$G$ is fixed by the CW steady state; $C$ (hence $\\tau=C/G$) is not. Two physical heat-path limits bracket it."""),
    code("""pd.DataFrame({s: {k: f"{v[0]:.3g} s  [{v[1]:.2g}–{v[2]:.2g}]" for k, v in tm.tau_limits(s, geo).items()}
              for s in ("graphene", "MoSe2")})"""),
    code("""# Interactive single run: pick any tau and see analytic vs numerical solution
case = tm.Case("demo", "MoSe2", (POWER_mW or D["P_inc"].central), SHORT_PULSE_us * 1e-6)
X = tm.central_inputs(D, geo=geo); X.tau = {"MoSe2": 3e-4, "graphene": 3e-4}
r = tm.evaluate(case, X)
t, y = tm.simulate_numerical(r["P_abs_W"], case.t_p, r["C_J_per_K"], r["G_W_per_K"], 3e-3)
plt.figure(figsize=(6, 3.4)); plt.axvspan(0, case.t_p*1e3, color="#efefef")
plt.plot(t*1e3, 298 + y, color="#00b894", label="numerical (Radau)")
plt.plot(t*1e3, 298 + tm.analytic_rise(t, r["P_abs_W"], case.t_p, r["C_J_per_K"], r["G_W_per_K"]), "k--", lw=1, label="analytic")
plt.xlabel("time (ms)"); plt.ylabel("T (K)"); plt.legend(frameon=False); plt.tight_layout(); plt.show()
print(f"tau = {r['tau_s']*1e6:.0f} us, end-of-pulse T = {298 + r['dT_end_K']:.0f} K, energy residual = "
      f"{tm.energy_budget(t, y, r['P_abs_W'], case.t_p, r['C_J_per_K'], r['G_W_per_K'])['rel_residual']:.1e}")"""),
    md("## 7. Full pipeline (radial study → Monte Carlo → figures → movies)"),
    code("""import importlib, run_analysis; importlib.reload(run_analysis)
argv = ["--n-mc", str(N_MC), "--short-pulse-us", str(SHORT_PULSE_us)]
if POWER_mW: argv += ["--power", str(POWER_mW)]
if LONG_PULSE_ms: argv += ["--long-pulse-ms", str(LONG_PULSE_ms)]
res = run_analysis.main(argv)"""),
    code("""summary = pd.read_csv(ROOT / "outputs/results/cases_summary.csv")
display(Markdown((ROOT / "outputs/results/summary_table.md").read_text(encoding="utf-8")))
summary[["case", "E_abs_uJ_p50", "dT_ss_K_p50", "F_end_radial_min", "F_end_radial_max", "T_end_K_p05", "T_end_K_p50",
         "T_end_K_p95", "T_end_full_bracket_K_p05", "T_end_full_bracket_K_p95", "radial_center_minus_hole_edge_K_central"]]"""),
    md("## 8. Figures"),
    code("""for f_ in sorted((ROOT / "outputs/figures").glob("fig*.png")):
    print(f_.name); display(Image(filename=str(f_), width=900))"""),
    md("## 9. Annotated TEM frames at 9.2 mW"),
    code("""for f_ in sorted((ROOT / "outputs/annotated_frames").glob("*_annotated.png")):
    print(f_.name); display(Image(filename=str(f_), width=1000))
json.loads((ROOT / "outputs/results/movie_analysis.json").read_text())"""),
    md("""## 10. Conclusion

See `REPORT.md` for the full discussion. In short: at 9.2 mW the 300 µs pulse is predicted to reach roughly 60–70 % of the
10 ms temperature *rise* (not 3 %, as energy scaling would suggest) with ~33× less absorbed energy and thermal dose,
so it is a cheap, informative test — best run as a short power ladder at 300 µs."""),
]
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = HERE / "pulse_width_thermal_model.ipynb"
nbf.write(nb, out)
print("wrote", out)

if "--execute" in sys.argv:
    from nbclient import NotebookClient

    nb = nbf.read(out, as_version=4)
    NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
    nbf.write(nb, out)
    print("executed OK")
