"""Blind fit of real STM cascades to the IPT grid (task 3). The authors' twist angle is never read here.

Generalises the matcher to an arbitrary bias/gate grid:
  nu    = (V_g - V_cnp)/dV from the panel's published gate calibration (meta 'gate_to_filling'), refined by a fitted
          lever-arm scale (0.90-1.10) and offset (+-0.2 nu) - the published calibrations are read off figure ticks
  E     shift dE0 + gamma*nu (bias offset, tip-induced gating)
  width thermal (reported T) + lock-in (reported V_rms, peak = sqrt(2) V_rms) + free extra Gaussian sigma_E, c weight r
  score Pearson correlation of preprocessed maps over |V| <= emax (column-normalised; same prep as the pseudo task)
Optional diagnostic: an energy-axis stretch lambda (A_theory(w) -> A(w / lambda)), which quantifies how much the
theoretical energy scale must change to match; it is degenerate with eps (interactions ~ 1/eps), so it is NOT used for the
parameter estimate, only to measure the energy-scale discrepancy.
"""
import re
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .data import theory_table, load_theory, setup_data
from .matcher import nearest_index

setup_data()
from cascade_hunters.forward import broaden  # noqa: E402

KB = 0.08617333


def _num(x, default):
    if isinstance(x, (int, float)):
        return float(x)
    m = re.search(r"[-+]?\d*\.?\d+", str(x or ""))
    return float(m.group()) if m else default


def instrument(panel_meta):
    T = _num(panel_meta.get("temperature_K"), 4.0)
    li = str(panel_meta.get("lockin", ""))
    m = re.search(r"V_rms\s*=\s*([\d.]+)\s*mV", li)
    vrms = float(m.group(1)) if m else 1.0
    m2 = re.search(r"amplitude\s*([\d.Ee+-]+)\s*V", li)
    if not m and m2:
        vrms = float(m2.group(1)) * 1e3 / np.sqrt(2)
    return dict(T=T, V_mod=np.sqrt(2) * vrms)


def calibration(panel_meta):
    c = panel_meta.get("gate_to_filling") or {}
    if "V_g_nu_minus4" in c:
        Vc = 0.5 * (c["V_g_nu_minus4"] + c["V_g_nu_plus4"]); dV = (c["V_g_nu_plus4"] - c["V_g_nu_minus4"]) / 8
        return Vc, dV
    return c.get("V_g_cnp", 0.0), c.get("V_per_nu", 9.5)


def prep_real(didv, bias, emax, step=0.8, smooth=1.5, nu=None, nu_bin=0.05):
    """Resample onto a uniform bias grid within |V|<=emax, bin gate columns to nu_bin, clip, normalise, smooth."""
    E = np.arange(-emax, emax + 1e-9, step)
    o = np.argsort(bias)
    D = np.array([np.interp(E, bias[o], col[o]) for col in np.asarray(didv, float).T]).T   # (n_E, n_gate)
    if nu is not None and nu_bin:
        edges = np.arange(np.floor(nu.min() / nu_bin) * nu_bin, nu.max() + nu_bin, nu_bin)
        b = np.digitize(nu, edges)
        keep = np.unique(b)
        D = np.stack([D[:, b == k].mean(1) for k in keep], 1)
        nu = np.array([nu[b == k].mean() for k in keep])
    D = np.clip(D, 0, None)
    D = D / (D.mean(0, keepdims=True) + 1e-12)
    D = gaussian_filter1d(D, smooth / step, axis=0)
    return E, D, nu


class RealFitter:
    def __init__(self, extra_sigma=(0.0, 1.0, 2.0, 3.5), r_cf=(0.0, 0.15, 0.3),
                 shifts=np.round(np.arange(-8, 8.01, 0.5), 2), stretch=(1.0,), names=None, source="ipt"):
        self.table = [r for r in theory_table() if names is None or r["name"] in names]
        self.extra_sigma, self.r_cf, self.shifts, self.stretch = extra_sigma, r_cf, shifts, stretch

    def _templates(self, c, E, inst, step=0.8, smooth=1.5):
        """(V, K, n_nu, n_E) prepped templates for variants V=(sigma, r, lambda) and shifts K."""
        out, var = [], []
        for lam in self.stretch:
            for r in self.r_cf:
                L0 = c.Af + r * c.Ac
                for s in self.extra_sigma:
                    Lb = broaden(L0, c.w, inst["T"], inst["V_mod"], s)
                    rows = []
                    for sh in self.shifts:
                        x = (E - sh) / lam
                        rows.append(np.array([np.interp(x, c.w, l) for l in Lb]))
                    R = np.clip(np.stack(rows), 0, None)
                    R = R / (R.mean(-1, keepdims=True) + 1e-12)
                    out.append(gaussian_filter1d(R, smooth / step, axis=-1))
                    var.append(dict(sigma_E=s, r_cf=r, stretch=lam))
        return np.stack(out), var

    def fit(self, didv, bias, gate, panel_meta, emax=None, nu_lim=3.7,
            scales=np.round(np.arange(0.90, 1.1001, 0.01), 3), offsets=np.round(np.arange(-0.2, 0.2001, 0.02), 3),
            dE0=np.round(np.arange(-3, 3.01, 0.5), 2), gamma=np.round(np.arange(-2, 2.01, 0.5), 2), nu_axis=None):
        """Returns list of dicts per candidate (sorted by score) with the best nuisance values."""
        bias = np.asarray(bias, float)
        emax = emax or min(60.0, np.floor(min(-bias.min(), bias.max())) - 2)
        inst = instrument(panel_meta)
        if nu_axis is None:
            Vc, dV = calibration(panel_meta)
            nu0 = (np.asarray(gate, float) - Vc) / dV
        else:
            nu0 = np.asarray(nu_axis, float)
        E, X, nu0 = prep_real(didv, bias, emax, nu=nu0)
        sel = np.abs(nu0) <= nu_lim + 0.25
        X, nu0 = X[:, sel], nu0[sel]
        S_, O_ = [a.ravel() for a in np.meshgrid(scales, offsets, indexing="ij")]
        NU = nu0[None, :] * S_[:, None] + O_[:, None]                    # (H, n_col): true nu of every column
        valid = np.abs(NU) <= nu_lim                                      # columns used for every hypothesis
        DE, GA = [a.ravel() for a in np.meshgrid(dE0, gamma, indexing="ij")]
        res = []
        for row in self.table:
            c = load_theory(row["name"])
            P, var = self._templates(c, E, inst)                          # (V, K, n_nu, n_E)
            q = (P.astype(np.float64) ** 2).sum(-1); m = P.sum(-1)
            idx = nearest_index(np.round(c.nu, 3), NU)                    # (H, n_col)
            G = np.einsum("ej,vkie->vkji", X, P, optimize=True)          # (V, K, n_col, n_nu)
            xs_c, xq_c = X.sum(0), (X ** 2).sum(0)
            jj = np.arange(NU.shape[1])
            ks = self.shifts[1] - self.shifts[0]

            def corr(v, h, e):
                """Pearson for arrays of hypotheses (broadcast over v, h, e)."""
                nu_h = NU[h]; ok = valid[h]; ix = idx[h]
                k = np.clip(np.round((DE[e][..., None] + GA[e][..., None] * nu_h - self.shifts[0]) / ks).astype(int), 0, len(self.shifts) - 1)
                vv = np.asarray(v)[..., None]
                num = np.where(ok, G[vv, k, jj, ix], 0).sum(-1)
                qq = np.where(ok, q[vv, k, ix], 0).sum(-1); mm = np.where(ok, m[vv, k, ix], 0).sum(-1)
                n = ok.sum(-1) * X.shape[0]
                xs = np.where(ok, xs_c, 0).sum(-1); xq = np.where(ok, xq_c, 0).sum(-1)
                return (num - xs * mm / n) / np.sqrt(np.clip((qq - mm ** 2 / n) * (xq - xs ** 2 / n), 1e-12, None))

            v0 = len(self.extra_sigma) * 1 + 1 if len(P) > 2 else 0           # r=0.15, sigma=1 as a start
            e0 = int(np.argmin(np.abs(DE) + np.abs(GA)))
            H = np.arange(len(S_)); Ve = np.arange(len(P)); Ee = np.arange(len(DE))
            for _ in range(3):                                            # coordinate ascent: gate <-> energy/width
                h0 = int(np.argmax(corr(np.full(len(H), v0), H, np.full(len(H), e0))))
                VV, EE = [a.ravel() for a in np.meshgrid(Ve, Ee, indexing="ij")]
                r = corr(VV, np.full(len(VV), h0), EE)
                b = int(np.argmax(r)); v0, e0 = int(VV[b]), int(EE[b])
            sc = float(r[b])
            res.append(dict(name=row["name"], theta=row["theta"], eps=row["eps"], w0w1=row["w0w1"], score=sc,
                            scale=float(S_[h0]), offset=float(O_[h0]), dE0=float(DE[e0]), gamma_tip=float(GA[e0]), **var[v0]))
        res.sort(key=lambda r: -r["score"])
        return dict(ranking=res, E=E, X=X, nu=nu0, emax=emax, instrument=inst)

    @staticmethod
    def render(name, best, E, nu_cols, inst, step=0.8, smooth=1.5):
        """Best-fit template on the data grid (for plots and residuals)."""
        c = load_theory(name)
        Lb = broaden(c.Af + best["r_cf"] * c.Ac, c.w, inst["T"], inst["V_mod"], best["sigma_E"])
        nu_true = nu_cols * best["scale"] + best["offset"]
        idx = nearest_index(np.round(c.nu, 3), nu_true)
        M = np.array([np.interp((E - best["dE0"] - best["gamma_tip"] * n) / best.get("stretch", 1.0), c.w, Lb[i])
                      for n, i in zip(nu_true, idx)]).T
        M = np.clip(M, 0, None); M = M / (M.mean(0, keepdims=True) + 1e-12)
        return gaussian_filter1d(M, smooth / step, axis=0)
