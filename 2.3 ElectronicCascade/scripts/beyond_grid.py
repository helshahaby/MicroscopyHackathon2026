"""Stretch goal + same-device consistency.

A. New IPT cascade outside the grid (theta 1.08, w0/w1 0.7, eps 12; computed with tbg-ipt using the grid's settings:
   IPT_TERMS=lmf, T 11.6 K, nu 0..4 step 0.1, params from cascade_hunters.params.write_params). Does it fit the maps whose
   blind fits sit on the eps = 10 grid edge better than eps 8/10? And how wide are its pinned windows?
B. Wong 2020 vs Oh 2021 (same device): refit Wong with Oh's bias window (|E| <= 37 meV) to separate a window effect from
   a real eps difference.

    python scripts/beyond_grid.py   -> outputs/solver/beyond_grid.json, outputs/figures/beyond_grid.png
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cascade_ai.data import setup_data, theory_table, load_theory
import cascade_ai.real as real
from cascade_ai.real import RealFitter

setup_data()
import cascade_hunters as ch  # noqa: E402
from cascade_hunters.io import mirrored  # noqa: E402
from cascade_hunters.forward import TheoryCascade  # noqa: E402
from fit_real import load_panel  # noqa: E402
from solver_bias import feats  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NEW = "th1.08_w0.7_xi10_eps12"
RUN = ROOT / "outputs" / "solver" / "runs" / NEW


def load_new():
    c = TheoryCascade.load(RUN)
    c.nu = np.round(c.nu, 2)
    return mirrored(c)


def main():
    new = load_new()
    print(f"{NEW}: {len(new.nu)} filling points (mirrored), nu_max {new.nu.max():.2f}")
    _orig = real.load_theory
    real.load_theory = lambda n: new if n == NEW else _orig(n)
    rows = [r for r in theory_table() if r["name"] in ("th1.08_w0.7_xi10_eps8", "th1.08_w0.7_xi10_eps10")]
    rows.append(dict(name=NEW, theta=1.08, eps=12.0, w0w1=0.7))
    fitter = RealFitter(extra_sigma=(0.0, 1.5, 3.0), r_cf=(0.0, 0.2))
    fitter.table = rows
    out = dict(new_cascade=NEW, n_points=int(len(new.nu)), fits={})
    for ds, panel, kind in [("oh2021", "fig1c", "stm"), ("wong2020", "fig3a", "stm"), ("choi2021natphys", "fig4a", "stm"), ("xiao2026", "fig4a", "nu2d")]:
        didv, bias, gate, pm, nu_axis = load_panel(ds, panel, kind)
        f = fitter.fit(didv, bias, gate, pm, nu_axis=nu_axis)
        sc = {r["name"]: round(r["score"], 4) for r in f["ranking"]}
        out["fits"][f"{ds}/{panel}"] = sc
        print(f"{ds}/{panel:10s}", sc)
    # pinned windows of the new cascade vs its grid neighbours and QMC
    sb = json.loads((ROOT / "outputs" / "real" / "solver_bias.json").read_text())
    fn = feats(new.Af.T, new.w, new.nu)
    out["windows"] = {NEW: fn["mean_width"], **{k: sb["ipt"][k]["mean_width"] for k in ("th1.08_w0.7_xi10_eps8", "th1.08_w0.7_xi10_eps10")},
                      "qmc": sb["qmc"]["mean_width"]}
    out["onsets"] = {NEW: fn["mean_onset"], **{k: sb["ipt"][k]["mean_onset"] for k in ("th1.08_w0.7_xi10_eps8", "th1.08_w0.7_xi10_eps10")},
                     "qmc": sb["qmc"]["mean_onset"]}
    print("windows", out["windows"], "onsets", out["onsets"])
    real.load_theory = _orig
    # B. Wong 2020 in Oh's bias window (all 86 grid cascades)
    full = RealFitter(extra_sigma=(0.0, 1.5, 3.0), r_cf=(0.0, 0.2))
    cons = {}
    for ds, panel, emax in [("wong2020", "fig1c_low_res", 37.0), ("wong2020", "fig1c_low_res", 60.0), ("oh2021", "fig1c", 37.0)]:
        didv, bias, gate, pm, nu_axis = load_panel(ds, panel, "stm")
        f = full.fit(didv, bias, gate, pm, emax=emax)
        top = f["ranking"][:5]
        s = np.array([r["score"] for r in top]); wgt = np.exp((s - s.max()) / 0.01); wgt /= wgt.sum()
        cons[f"{ds}/{panel}@{emax:g}meV"] = dict(best=top[0]["name"], r=round(top[0]["score"], 4),
                                                 top5=[(r["name"], round(r["score"], 4)) for r in top],
                                                 theta_w=float(wgt @ [r["theta"] for r in top]), eps_w=float(wgt @ [r["eps"] for r in top]),
                                                 w0w1_w=float(wgt @ [r["w0w1"] for r in top]))
        print(f"{ds}/{panel} |E|<={emax:g}:", cons[f"{ds}/{panel}@{emax:g}meV"])
    out["same_device"] = cons
    (ROOT / "outputs" / "solver" / "beyond_grid.json").write_text(json.dumps(out, indent=1))
    # figure: new cascade next to its eps 10 neighbour
    old = load_theory("th1.08_w0.7_xi10_eps10")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for a, c, t in zip(ax, (old, new), ("grid: θ=1.08, w0/w1=0.7, ε=10", "NEW (tbg-ipt): θ=1.08, w0/w1=0.7, ε=12")):
        s = np.abs(c.w) <= 60
        A = c.Af[:, s]
        a.pcolormesh(c.w[s], c.nu, A / (A.mean(1, keepdims=True) + 1e-12), cmap="Blues", vmax=4, shading="nearest", rasterized=True)
        a.set(title=t, xlabel="ω (meV)")
    ax[0].set_ylabel("ν")
    fig.tight_layout(); fig.savefig(ROOT / "outputs" / "figures" / "beyond_grid.png", dpi=110)


if __name__ == "__main__":
    main()
