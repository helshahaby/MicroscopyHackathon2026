"""Task 3: blind fits of the real STM/STS cascade maps to the IPT grid, with bootstrap uncertainty, feature comparison
against the best-fit IPT cascade and the QMC reference, and figures. The authors' twist angle is read only AFTER the fit,
for the comparison table.

    python scripts/fit_real.py            # -> outputs/real/*.json, outputs/real/*.png, submissions/real_experiments.csv
"""
import json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from cascade_ai.data import setup_data, load_theory
from cascade_ai.real import RealFitter, calibration
from cascade_ai.qmc import load_qmc, cascade_metrics, ridge

setup_data()
import cascade_hunters as ch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "real"
PANELS = [  # (dataset, panel, kind)
    ("wong2020", "fig1c_low_res", "stm"),
    ("wong2020", "fig1c_high_res", "stm"),
    ("oh2021", "fig1c", "stm"),
    ("wong2020", "fig3a", "stm"),
    ("choi2021natphys", "fig4a", "stm"),
    ("zhang2026", "fig1b", "nu2d"),
    ("xiao2026", "fig4a", "nu2d"),
]


def load_panel(ds, panel, kind):
    e = ch.load_experiment(ds, panel)
    pm = e["panel_meta"]
    if kind == "nu2d":
        i0 = int(np.argmin(np.abs(e["bias"])))
        gate = e.get("gate", e.get("gate_index"))
        return e["didv"], e["bias"], gate, pm, e["nu_2d"][i0]
    return e["didv"], e["bias"], e["gate"], pm, None


def bootstrap(fitter, fit, top=12, n_boot=200, block=0.25, seed=0):
    """Block bootstrap over filling: resample blocks of columns, re-score the top candidates at their fitted nuisance.
    Returns the win frequency of every candidate (a bootstrap 'posterior' that reflects data noise, not model error)."""
    rng = np.random.default_rng(seed)
    E, X, nu = fit["E"], fit["X"], fit["nu"]
    rk = fit["ranking"][:top]
    T = []
    for r in rk:
        M = RealFitter.render(r["name"], r, E, nu, fit["instrument"])
        T.append(M)
    nb = max(1, int(np.ceil((nu.max() - nu.min()) / block)))
    bid = np.minimum(((nu - nu.min()) / block).astype(int), nb - 1)
    valid = [np.abs(nu * r["scale"] + r["offset"]) <= 3.7 for r in rk]
    wins = np.zeros(top)
    for _ in range(n_boot):
        pick = rng.integers(nb, size=nb)
        cols = np.concatenate([np.where(bid == b)[0] for b in pick])
        sc = []
        for M, v in zip(T, valid):
            c = cols[v[cols]]
            a, b = X[:, c].ravel(), M[:, c].ravel()
            sc.append(np.corrcoef(a, b)[0, 1])
        wins[int(np.argmax(sc))] += 1
    return [dict(name=r["name"], theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"], p_boot=float(w / n_boot))
            for r, w in zip(rk, wins)]


def official_features(M, E, nu, emax=60.0):
    """The organisers' feature definitions (cascade_hunters.features): pinned windows and resets of a map (n_E, n_nu)."""
    from cascade_hunters import features as F
    o = np.argsort(nu)
    M, nu = np.asarray(M)[:, o], np.asarray(nu)[o]
    win = F.windows(F.pinned(M, E, tol=4.0, emax=emax), nu)
    win = [(float(a), float(b)) for a, b in win if b - a > 1e-6]
    return dict(pinned_windows=win, window_widths=[round(b - a, 3) for a, b in win],
                resets=[round(float(r), 3) for r in F.resets(M, E, nu, jump=8.0, emax=emax)])


def exp_metrics(fit, best):
    """Cascade metrics of the measured map on the fitted filling axis vs the best-fit IPT template."""
    E, X, nu = fit["E"], fit["X"], fit["nu"] * best["scale"] + best["offset"]
    o = np.argsort(nu)
    m_exp, r_exp = cascade_metrics(nu[o], E, X[:, o].T, tol=4.0, wmax=min(60, fit["emax"]), side=(-4, -3, -2, -1, 0, 1, 2, 3))
    M = RealFitter.render(best["name"], best, fit["E"], fit["nu"], fit["instrument"])
    m_th, r_th = cascade_metrics(nu[o], E, M[:, o].T, tol=4.0, wmax=min(60, fit["emax"]), side=(-4, -3, -2, -1, 0, 1, 2, 3))
    return m_exp, m_th, (nu[o], r_exp, r_th), M


def figure(name, fit, best, M, ridges, path):
    E, X, nu = fit["E"], fit["X"], fit["nu"] * best["scale"] + best["offset"]
    o = np.argsort(nu)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    vmax = np.percentile(X, 99.5)
    for a, D, t in zip(ax, (X, M, X - M), ("measured (preprocessed)", f"best IPT: {best['name']}", "residual")):
        kw = dict(cmap="RdBu_r", vmin=-vmax / 2, vmax=vmax / 2) if t == "residual" else dict(cmap="magma", vmin=0, vmax=vmax)
        a.pcolormesh(E, nu[o], D[:, o].T, shading="nearest", rasterized=True, **kw)
        a.set_title(t, fontsize=10); a.set_xlabel("E (meV)")
    nu_s, r_exp, r_th = ridges
    ax[0].plot(r_exp, nu_s, ".", ms=2, c="cyan", label="ridge (exp)")
    ax[1].plot(r_th, nu_s, ".", ms=2, c="cyan", label="ridge (IPT)")
    ax[0].set_ylabel("filling nu (fitted calibration)")
    fig.suptitle(f"{name}: r = {best['score']:.3f}; theta={best['theta']}, eps={best['eps']}, w0/w1={best['w0w1']}", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


STRETCH = (1.0, 0.8, 0.65, 0.5, 0.4)


def qmc_panel():
    """The QMC reference map dressed as a measurement (no instrument broadening), to see where IPT puts it."""
    nu, w, A = load_qmc()
    s = np.abs(w) <= 70
    pm = dict(temperature_K=0.0, lockin="V_rms = 0.0 mV", gate_to_filling=dict(V_g_cnp=0.0, V_per_nu=1.0))
    return A[:, s].T, w[s], nu, pm, nu


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fitter = RealFitter(extra_sigma=(0.0, 1.5, 3.0), r_cf=(0.0, 0.2))
    fitter_s = RealFitter(extra_sigma=(0.0, 1.5, 3.0), r_cf=(0.0, 0.2), stretch=STRETCH)
    rows, allres = [], {}
    stretch_rows = []
    for ds, panel, kind in PANELS + [("qmc", "cascade_plot_2", "qmc")]:
        t = time.time()
        didv, bias, gate, pm, nu_axis = qmc_panel() if kind == "qmc" else load_panel(ds, panel, kind)
        fit = fitter.fit(didv, bias, gate, pm, nu_axis=nu_axis)
        fit_s = fitter_s.fit(didv, bias, gate, pm, nu_axis=nu_axis)
        bs = fit_s["ranking"][0]
        stretch_rows.append(dict(dataset=ds, panel=panel, corr_no_stretch=fit["ranking"][0]["score"], corr_stretch=bs["score"],
                                 stretch=bs["stretch"], best_stretch_model=bs["name"], theta=bs["theta"], eps=bs["eps"], w0w1=bs["w0w1"],
                                 eps_equiv=bs["eps"] / bs["stretch"]))
        best = fit["ranking"][0]
        boot = bootstrap(fitter, fit)
        p = np.array([b["p_boot"] for b in boot])
        th = np.array([b["theta"] for b in boot]); ep = np.array([b["eps"] for b in boot]); ww = np.array([b["w0w1"] for b in boot])
        est = dict(theta=float(p @ th), eps=float(p @ ep), w0w1=float(p @ ww),
                   theta_sigma=float(np.sqrt(max(p @ th ** 2 - (p @ th) ** 2, 0)) + 0.01),
                   eps_sigma=float(np.sqrt(max(p @ ep ** 2 - (p @ ep) ** 2, 0)) + 0.5),
                   w0w1_sigma=float(np.sqrt(max(p @ ww ** 2 - (p @ ww) ** 2, 0)) + 0.05))
        m_exp, m_th, ridges, M = exp_metrics(fit, best)
        figure(f"{ds}/{panel}", fit, best, M, ridges, OUT / f"{ds}_{panel}.png")
        measured_theta = pm.get("twist_angle_deg")            # read only now, after the fit
        res = dict(dataset=ds, panel=panel, emax=fit["emax"], instrument=fit["instrument"], best=best,
                   stretch_fit=dict(best=bs, top5=fit_s["ranking"][:5]),
                   top10=fit["ranking"][:10], bootstrap=boot, estimate=est, metrics_exp=m_exp, metrics_ipt_fit=m_th,
                   residual_rms=float(np.sqrt(np.mean((fit["X"] - M) ** 2))), measured_twist_deg=measured_theta,
                   official_features=dict(
                       measured=official_features(fit["X"], fit["E"], fit["nu"] * best["scale"] + best["offset"], fit["emax"]),
                       best_ipt=official_features(M, fit["E"], fit["nu"] * best["scale"] + best["offset"], fit["emax"])),
                   calibration_published=dict(zip(("V_cnp", "dV_per_nu"), calibration(pm))))
        allres[f"{ds}/{panel}"] = res
        np.savez_compressed(OUT / f"{ds}_{panel}_maps.npz", E=fit["E"], nu=fit["nu"] * best["scale"] + best["offset"], X=fit["X"], M=M)
        if ds != "qmc": rows.append(dict(dataset=ds, panel=panel, theta=round(est["theta"], 4), eps=round(est["eps"], 3), w0w1=round(est["w0w1"], 3),
                         theta_sigma=round(est["theta_sigma"], 4), eps_sigma=round(est["eps_sigma"], 3), w0w1_sigma=round(est["w0w1_sigma"], 3),
                         best_grid=best["name"], corr=round(best["score"], 4), measured_twist_deg=measured_theta))
        print(f"{ds}/{panel:16s} {time.time() - t:5.0f}s  best {best['name']} r={best['score']:.3f}  est theta={est['theta']:.3f}"
              f"+-{est['theta_sigma']:.3f} eps={est['eps']:.1f}+-{est['eps_sigma']:.1f} w={est['w0w1']:.2f}  | "
              f"stretch fit: lambda={bs['stretch']} r={bs['score']:.3f} {bs['name']}  | measured {measured_theta}", flush=True)
        (OUT / "real_fits.json").write_text(json.dumps(allres, indent=1, default=float))
        (OUT / "stretch_diagnostic.json").write_text(json.dumps(stretch_rows, indent=1, default=float))
    # QMC reference: which IPT grid cascade does it resemble, and how do the metrics differ?
    nu, w, A = load_qmc()
    m_q, _ = cascade_metrics(nu, w, A, tol=4.0)
    m_q["official_features"] = official_features(A.T, w, nu)
    # the same official features on the IPT grid, for the solver-bias comparison (clean theory, no instrument)
    ipt = {}
    for r in __import__("cascade_ai.data", fromlist=["x"]).theory_table():
        c = load_theory(r["name"])
        f = official_features(c.Af.T, c.w, c.nu)
        mt, _ = cascade_metrics(c.nu, c.w, c.Af, tol=4.0)
        ipt[r["name"]] = dict(theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"], mean_window=mt["mean_window"], mean_reset=mt["mean_reset"],
                              mean_official_width=float(np.mean(f["window_widths"])) if f["window_widths"] else 0.0,
                              n_resets=len(f["resets"]))
    (OUT / "ipt_grid_metrics.json").write_text(json.dumps(ipt, indent=1))
    import csv
    with open(ROOT / "submissions" / "real_experiments.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    (OUT / "qmc_metrics.json").write_text(json.dumps(m_q, indent=1))
    print("done")


if __name__ == "__main__":
    main()
