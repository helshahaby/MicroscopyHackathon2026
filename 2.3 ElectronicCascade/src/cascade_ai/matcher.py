"""Calibration-aware template matcher (simulation-based inference with nuisance profiling).

For every candidate cascade c, the instrument (nuisance) parameters of the public forward model are fitted to the map:
  gate map      nu(V_g) from V_g = V_cnp + dV*nu + c_nl*nu^2, constrained by the gate range of the map (columns outside
                [-nu_max, nu_max] of the cascade are dropped by the measurement model, so the first/last columns sit at
                nu = -/+ nu_max to within one gate step: the analogue of calibrating on the nu = +-4 band insulators)
  energy shift  dE(nu) = dE0 + gamma_tip * nu (bias offset + tip-induced gating)
  resolution    one 'warm-broad' scale s: T = 2.5 s K, V_mod = 1.25 s mV, sigma_E = 1.0 s meV, c weight r = 0.15 s
and the profile score is the maximal Pearson correlation of the preprocessed maps. The 86 profile scores are turned into
a posterior with a temperature calibrated on synthetic data (see ensemble.py).

Speed: Pearson of column-normalised maps decomposes over columns, so for a fixed template set every gate/energy hypothesis
costs one gather of a precomputed (data column x theory column) inner-product table.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .data import theory_table, load_theory, setup_data
from .preprocess import prep, EMAX, SMOOTH_MEV, WONG_BIAS

setup_data()
from cascade_hunters.forward import broaden  # noqa: E402

SCALES = (0.0, 0.5, 1.0, 1.5, 2.0, 2.6)        # 'warm-broad' resolution scales (x nominal Wong 2020 values)
SHIFT_STEP = 0.4                                 # meV
SHIFT_MAX = 8.0                                  # meV
SHIFTS = np.round(np.arange(-SHIFT_MAX, SHIFT_MAX + 1e-9, SHIFT_STEP), 3)


def appearance(s):
    return dict(T_exp=2.5 * s, V_mod=1.25 * s, sigma_E=1.0 * s, r_cf=min(0.15 * s, 0.3))


class CandidateBank:
    """Broadened LDOS rows of every cascade for every resolution scale, on the fine theory w grid (|w| <= 90 meV)."""

    def __init__(self, scales=SCALES, bias=WONG_BIAS):
        self.table = theory_table()
        self.scales = scales
        self.bias = bias
        self.sel = np.abs(bias) <= EMAX
        self.cands = []
        for r in self.table:
            c = load_theory(r["name"])
            wsel = np.abs(c.w) <= 90.0
            rows = []
            for s in scales:
                a = appearance(s)
                L = c.Af + a["r_cf"] * c.Ac
                Lb = broaden(L, c.w, a["T_exp"], a["V_mod"], a["sigma_E"]) if s > 0 else L
                rows.append(Lb[:, wsel].astype(np.float32))
            nu = np.round(c.nu, 3)
            self.cands.append(dict(name=r["name"], theta=r["theta"], eps=r["eps"], w0w1=r["w0w1"], nu=nu,
                                   nu_max=float(nu[-1]), w=c.w[wsel], L=np.stack(rows)))   # L: (S, n_nu, n_w)
        # templates at zero shift (stage 1): prepped, (S, n_nu, n_sel)
        for cd in self.cands:
            cd["P0"] = self.templates(cd, np.array([0.0]))[:, 0]

    def templates(self, cd, shifts):
        """Prepped template columns for the given energy shifts: (S, K, n_nu, n_sel); observed(V) = L(V - shift)."""
        w = cd["w"]; dw = w[1] - w[0]
        V = self.bias[None, :] - np.asarray(shifts)[:, None]                 # (K, n_bias)
        x = (V - w[0]) / dw
        i0 = np.clip(np.floor(x).astype(int), 0, len(w) - 2)
        f = np.clip(x - i0, 0, 1)
        L = cd["L"]                                                          # (S, n_nu, n_w)
        R = L[:, :, i0] * (1 - f) + L[:, :, i0 + 1] * f                       # (S, n_nu, K, n_bias)
        R = np.transpose(R, (0, 2, 1, 3))[..., self.sel]                     # (S, K, n_nu, n_sel)
        R = np.clip(R, 0, None)
        R = R / (R.mean(-1, keepdims=True) + 1e-12)
        return gaussian_filter1d(R, SMOOTH_MEV / (self.bias[1] - self.bias[0]), axis=-1).astype(np.float32)


def nearest_index(nu_grid, x):
    """Index of the nearest available theory filling (as the forward model does: never blends across a jump)."""
    j = np.searchsorted(nu_grid, x)
    j = np.clip(j, 1, len(nu_grid) - 1)
    left = nu_grid[j - 1]; right = nu_grid[j]
    return np.where(np.abs(x - left) <= np.abs(right - x), j - 1, j)


def gate_hypotheses(gate, nu_max, n_edge=5, cnl=np.round(np.arange(-0.2, 0.2001, 0.02), 3), pad=0.0):
    """Gate maps consistent with the column range: g(-nu_max) in (gate0-1, gate0], g(nu_max) in [gateN, gateN+1).
    Returns arrays (H,) of V_cnp, dV, c_nl and the fillings (H, n_gate) of the columns."""
    g0, g1 = gate[0], gate[-1]
    step = abs(gate[1] - gate[0]) if len(gate) > 1 else 1.0
    t = (np.arange(n_edge) + 0.5) / n_edge
    A = g0 - step * (1 + pad) + step * (1 + 2 * pad) * t
    B = g1 - step * pad + step * (1 + 2 * pad) * t
    A, B, C = [x.ravel() for x in np.meshgrid(A, B, cnl, indexing="ij")]
    dV = (B - A) / (2 * nu_max)
    Vc = 0.5 * (A + B) - C * nu_max ** 2
    nu = _inv(gate[None, :], Vc[:, None], dV[:, None], C[:, None])
    return Vc, dV, C, nu


def _inv(g, Vc, dV, c):
    c = np.where(np.abs(c) < 1e-9, 1e-9, c)
    disc = np.clip(dV ** 2 - 4 * c * (Vc - g), 0, None)
    return (-dV + np.sqrt(disc)) / (2 * c)


class Matcher:
    def __init__(self, bank=None, topk=12, n_edge=5, dE0=np.round(np.arange(-1.6, 1.61, 0.4), 2),
                 gamma=np.round(np.arange(-1.6, 1.61, 0.4), 2), use_gate_prior=True):
        self.bank = bank or CandidateBank()
        self.topk, self.n_edge = topk, n_edge
        self.dE0, self.gamma = dE0, gamma
        self.use_gate_prior = use_gate_prior

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _corr(G, q, m, Xn, N, idx, k=None):
        """Pearson for hypotheses: G (..., n_gate, n_nu) inner products, q/m (..., n_nu) template sum sq / sum."""
        if k is None:
            j = np.arange(idx.shape[-1])
            num = G[..., j, idx].sum(-1)
            qq = q[..., idx].sum(-1); mm = m[..., idx].sum(-1)
        else:
            j = np.arange(idx.shape[-1])
            num = G[..., k, j, idx].sum(-1)
            qq = q[..., k, idx].sum(-1); mm = m[..., k, idx].sum(-1)
        den = np.sqrt(np.clip(qq - mm ** 2 / N, 1e-12, None)) * Xn
        return num / den

    def fit(self, didv, gate, bias=None):
        """Profile scores of all candidates. Returns dict(scores (86,), best nuisance per candidate)."""
        bias = self.bank.bias if bias is None else bias
        assert np.allclose(bias, self.bank.bias, atol=1e-3), "map must be on the Wong 2020 low-res bias grid"
        X = prep(didv, bias)                          # (n_sel, n_gate)
        Xc = X - X.mean()
        Xn = np.linalg.norm(Xc)
        N = X.size
        gate = np.asarray(gate, float)
        n_cand = len(self.bank.cands)
        s1 = np.full(n_cand, -np.inf)
        st1 = [None] * n_cand
        hyp_cache = {}
        for ci, cd in enumerate(self.bank.cands):
            key = cd["nu_max"]
            if key not in hyp_cache:
                hyp_cache[key] = gate_hypotheses(gate, key, self.n_edge)
            Vc, dV, C, nu = hyp_cache[key]
            idx = nearest_index(cd["nu"], nu)                          # (H, n_gate)
            P = cd["P0"]                                               # (S, n_nu, n_sel)
            G = np.einsum("en,sie->sni", Xc, P, optimize=True)         # (S, n_gate, n_nu)
            q = (P.astype(np.float64) ** 2).sum(-1); m = P.sum(-1, dtype=np.float64)
            r = np.stack([self._corr(G[s], q[s], m[s], Xn, N, idx) for s in range(len(P))])  # (S, H)
            r = r + self._prior(dV, C, Vc)[None, :]
            b = np.unravel_index(np.argmax(r), r.shape)
            s1[ci] = r[b]
            st1[ci] = dict(s=b[0], h=b[1])
        # stage 2: energy shifts for the top-k candidates
        order = np.argsort(-s1)[: self.topk]
        s2 = s1.copy()
        nuis = [dict(stage=1, scale=self.bank.scales[st1[i]["s"]], V_cnp=float(hyp_cache[self.bank.cands[i]["nu_max"]][0][st1[i]["h"]]),
                     dV_per_nu=float(hyp_cache[self.bank.cands[i]["nu_max"]][1][st1[i]["h"]]),
                     c_nl=float(hyp_cache[self.bank.cands[i]["nu_max"]][2][st1[i]["h"]]), dE0=0.0, gamma_tip=0.0)
                for i in range(n_cand)]
        DE, GA = [x.ravel() for x in np.meshgrid(self.dE0, self.gamma, indexing="ij")]
        for ci in order:
            cd = self.bank.cands[ci]
            Vc, dV, C, nu = hyp_cache[cd["nu_max"]]
            idx = nearest_index(cd["nu"], nu)
            sb = st1[ci]["s"]
            srange = [s for s in (sb - 1, sb, sb + 1) if 0 <= s < len(self.bank.scales)]
            best = (-np.inf, None)
            prior = self._prior(dV, C, Vc)
            for s in srange:
                P = self.bank.templates(dict(cd, L=cd["L"][s:s + 1]), SHIFTS)[0]   # (K, n_nu, n_sel)
                G = np.einsum("en,kie->kni", Xc, P, optimize=True)                  # (K, n_gate, n_nu)
                q = (P.astype(np.float64) ** 2).sum(-1); m = P.sum(-1, dtype=np.float64)
                jj = np.arange(len(gate))
                for e in range(len(DE)):
                    sh = DE[e] + GA[e] * nu                                         # (H, n_gate)
                    k = np.clip(np.round((sh + SHIFT_MAX) / SHIFT_STEP).astype(int), 0, len(SHIFTS) - 1)
                    num = G[k, jj[None, :], idx].sum(-1)
                    qq = q[k, idx].sum(-1); mm = m[k, idx].sum(-1)
                    r = num / (np.sqrt(np.clip(qq - mm ** 2 / N, 1e-12, None)) * Xn) + prior \
                        + self._eprior(DE[e], GA[e])
                    h = int(np.argmax(r))
                    if r[h] > best[0]:
                        best = (r[h], (s, h, e))
            s, h, e = best[1]
            s2[ci] = best[0]
            nuis[ci] = dict(stage=2, scale=self.bank.scales[s], V_cnp=float(Vc[h]), dV_per_nu=float(dV[h]), c_nl=float(C[h]),
                            dE0=float(DE[e]), gamma_tip=float(GA[e]))
        return dict(scores=s2, stage1=s1, nuisance=nuis, order=order)

    # weak priors (log-scale small) that break ties towards the nominal instrument; in correlation units
    def _prior(self, dV, C, Vc):
        if not self.use_gate_prior:
            return np.zeros_like(dV)
        return -1e-3 * (((dV - 9.5) / 0.6) ** 2 + (C / 0.1) ** 2 + (Vc / 1.0) ** 2)

    def _eprior(self, dE0, gamma):
        if not self.use_gate_prior:
            return 0.0
        return -1e-3 * ((dE0 / 1.0) ** 2 + (gamma / 1.0) ** 2)
