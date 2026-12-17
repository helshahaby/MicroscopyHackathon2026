"""Deep-ensemble inference and calibration.

For M members with outputs (mu_i, sigma_i^2):
  mean      = 1/M sum mu_i
  epistemic = 1/M sum (mu_i - mean)^2            (disagreement between members)
  aleatoric = 1/M sum sigma_i^2                  (learned heteroscedastic noise)
  total var = aleatoric + epistemic
Calibration: one scalar s, fitted on the VALIDATION split only, so that the central 90 % Gaussian
interval mean +/- 1.645 s sigma covers 90 % of validation missing pixels. Test data never touch it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from gapsense.data.catalog import Normaliser
from gapsense.models.unet import ResUNet, pad_to
from gapsense.uncertainty.calibration import coverage_curve, fit_scale  # noqa: F401

Z90 = 1.6448536269514722


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_member(path, dev=None):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = ResUNet(**ck["model_kwargs"])
    model.load_state_dict(ck["state_dict"])
    return model.to(dev or device()).eval(), ck


class Ensemble:
    def __init__(self, paths, calibration_scale=1.0, dev=None):
        self.dev = dev or device()
        self.members, self.meta = [], []
        for p in paths:
            m, ck = load_member(p, self.dev)
            self.members.append(m)
            self.meta.append({k: v for k, v in ck.items() if k != "state_dict"})
        self.n_prev = self.members[0].n_prev
        self.scale = float(calibration_scale)

    @classmethod
    def from_dir(cls, d, pattern="member_*.pt", use_calibration=True, **kw):
        d = Path(d)
        paths = sorted(d.glob(pattern))
        if not paths:
            raise FileNotFoundError(f"no checkpoints matching {pattern} in {d}")
        s = 1.0
        cal = d / "calibration.json"
        if use_calibration and cal.exists():
            s = json.loads(cal.read_text())["scale"]
        return cls(paths, s, **kw)

    @torch.no_grad()
    def predict(self, img, mask, prev=None, members=None):
        """img: (H,W) original scale (missing values ignored); mask True=missing.
        Returns dict of original-scale arrays: mean, std (calibrated), std_raw, aleatoric_std,
        epistemic_std, member_means (M,H,W)."""
        img = np.asarray(img, np.float64)
        obs = ~mask
        norm = Normaliser.fit(img, obs)            # from measured pixels only
        x = norm.fwd(np.where(obs, img, norm.lo))
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32))[None, None].to(self.dev)
        xt, mt = t(x), t(obs.astype(np.float32))
        pv = None
        if self.n_prev:
            if prev is None:
                raise ValueError("temporal model needs the previous frame")
            pv = t(Normaliser.fit(prev).fwd(prev))
        mult = self.members[0].multiple
        xt, (H, W) = pad_to(xt, mult)
        mt, _ = pad_to(mt, mult)
        if pv is not None:
            pv, _ = pad_to(pv, mult)
        mus, vars_ = [], []
        sel = self.members if members is None else [self.members[i] for i in members]
        for m in sel:
            with torch.autocast(self.dev.type, dtype=torch.bfloat16, enabled=self.dev.type == "cuda"):
                mu, lv, _ = m(xt, mt, pv)
            mus.append(mu[0, 0, :H, :W].float().cpu().numpy())
            vars_.append(lv[0, 0, :H, :W].float().exp().cpu().numpy())
        mus, vars_ = np.stack(mus), np.stack(vars_)
        mean_n = mus.mean(0)
        epi = mus.var(0)
        ale = vars_.mean(0)
        std_n = np.sqrt(ale + epi)
        std_n[obs] = 0.0
        mean = norm.inv(mean_n)
        mean[obs] = img[obs]                       # measured pixels returned bit-exact
        out = dict(mean=mean, std_raw=norm.inv_scale(std_n), std=norm.inv_scale(std_n) * self.scale,
                   aleatoric_std=norm.inv_scale(np.sqrt(ale)), epistemic_std=norm.inv_scale(np.sqrt(epi)),
                   member_means=norm.inv(mus))
        out["aleatoric_std"][obs] = 0
        out["epistemic_std"][obs] = 0
        return out
