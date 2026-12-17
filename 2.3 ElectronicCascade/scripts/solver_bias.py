"""Task 3: IPT solver bias vs the CT-QMC reference, and where the measured cascade features sit.

Features use the organisers' definitions (cascade_hunters.features: ridge, pinned, windows, resets), evaluated in the
cascade window |E| <= 20 meV (wider windows let the ridge lock onto the broad flat-band humps of the measured maps):
  pinned window  ridge within 3 meV of E_F;  width = extent in nu (windows shorter than 0.05 dropped)
  pin onset      start of the window measured from the integer below (|nu| side, both signs folded)
  reset          ridge jump > 6 meV, position measured from the integer below
Outputs outputs/real/solver_bias.json and outputs/figures/solver_bias.png.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cascade_ai.data import setup_data, theory_table, load_theory
from cascade_ai.qmc import load_qmc

setup_data()
from cascade_hunters import features as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EMAX, TOL, JUMP = 20.0, 3.0, 6.0


def feats(M, E, nu):
    """M (n_E, n_nu). Returns windows [(a,b)], widths, onsets (fractional, |nu| folded), resets (fractional)."""
    o = np.argsort(nu); M = np.asarray(M)[:, o]; nu = np.asarray(nu)[o]
    win = [(float(a), float(b)) for a, b in F.windows(F.pinned(M, E, tol=TOL, emax=EMAX), nu) if b - a > 0.05]
    res = [float(r) for r in F.resets(M, E, nu, jump=JUMP, emax=EMAX)]
    onset = []
    for a, b in win:                       # onset from the integer on the CNP side, folded to |nu|
        lo = min(abs(a), abs(b))
        if 0.0 < max(abs(a), abs(b)) <= 3.9:
            onset.append(lo - np.floor(lo + 1e-9))
    return dict(windows=win, widths=[b - a for a, b in win], onsets=onset, resets=res,
                mean_width=float(np.mean([b - a for a, b in win])) if win else 0.0,
                mean_onset=float(np.mean(onset)) if onset else np.nan, n_windows=len(win))


def main():
    out = {"definition": dict(emax_meV=EMAX, pinned_tol_meV=TOL, reset_jump_meV=JUMP, source="cascade_hunters.features")}
    nu, w, A = load_qmc()
    q = feats(A.T, w, nu)
    out["qmc"] = q
    ipt = {}
    for r in theory_table():
        c = load_theory(r["name"])
        f = feats(c.Af.T, c.w, c.nu)
        ipt[r["name"]] = dict(theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"], **{k: f[k] for k in ("mean_width", "mean_onset", "n_windows", "widths")})
    out["ipt"] = ipt
    meas = {}
    for k in ("oh2021_fig1c", "wong2020_fig1c_low_res", "wong2020_fig1c_high_res", "wong2020_fig3a", "choi2021natphys_fig4a",
              "xiao2026_fig4a", "zhang2026_fig1b"):
        p = ROOT / "outputs" / "real" / f"{k}_maps.npz"
        if p.exists():
            d = np.load(p)
            meas[k] = feats(d["X"], d["E"], d["nu"])
    out["measured"] = meas
    wi = np.array([v["mean_width"] for v in ipt.values()])
    on = np.array([v["mean_onset"] for v in ipt.values()])
    out["summary"] = dict(qmc_mean_width=q["mean_width"], ipt_mean_width_median=float(np.median(wi)), ipt_mean_width_max=float(wi.max()),
                          ipt_cascades_wider_than_qmc=int((wi >= q["mean_width"]).sum()),
                          qmc_mean_onset=q["mean_onset"], ipt_mean_onset_median=float(np.nanmedian(on)),
                          measured_mean_width={k: v["mean_width"] for k, v in meas.items()})
    (ROOT / "outputs" / "real" / "solver_bias.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"], indent=1))
    # figure: mean pinned-window width vs eps, per theta (w0/w1 = 0.8), QMC and measured as reference lines
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
    cols = plt.cm.Blues(np.linspace(0.35, 1, 6))
    for th, cc in zip((1.0, 1.02, 1.04, 1.06, 1.08, 1.1), cols):
        pts = sorted((v["eps"], v["mean_width"], v["mean_onset"]) for v in ipt.values() if abs(v["theta"] - th) < 1e-6 and abs(v["w0w1"] - 0.8) < 1e-6)
        if pts:
            e, wd, onv = zip(*pts)
            ax[0].plot(e, wd, "-o", color=cc, ms=5, lw=2, label=f"IPT θ={th:.2f}")
            ax[1].plot(e, onv, "-o", color=cc, ms=5, lw=2)
    ax[0].axhline(q["mean_width"], color="#f47230", lw=2, label="QMC reference")
    ax[1].axhline(q["mean_onset"], color="#f47230", lw=2)
    for (k, v), ls in zip(meas.items(), ("--", ":", "-.", (0, (5, 1)), (0, (1, 1)), (0, (3, 1, 1, 1)), (0, (8, 2)))):
        if v["n_windows"]:
            ax[0].axhline(v["mean_width"], color="#444", lw=1.2, ls=ls, label=f"measured {k} (n={v['n_windows']})")
    ax[0].set(xlabel="ε", ylabel="mean pinned-window width (ν)", title="Pinned windows: IPT grid (w0/w1 = 0.8) vs QMC vs measured")
    ax[1].set(xlabel="ε", ylabel="pin onset after integer (ν)", title="Pin onset: IPT pins later than QMC")
    ax[0].legend(fontsize=7, ncol=2); fig.tight_layout()
    (ROOT / "outputs" / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(ROOT / "outputs" / "figures" / "solver_bias.png", dpi=110)


if __name__ == "__main__":
    main()
