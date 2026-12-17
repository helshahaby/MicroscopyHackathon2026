"""Configurable, modality-specific training losses.

Defaults (config/*.yaml):
  SICM/SPM topography : beta-NLL + L1 + gradient-consistency (keeps edges/steps, discourages blur)
  STEM lattice        : beta-NLL + L1 + Fourier-amplitude loss (keeps lattice frequencies)
TV is available but off by default: it rewards smoothing, which the challenge penalises.
"""
from __future__ import annotations

import torch


def beta_nll(mean, logvar, target, w, beta=0.5):
    """Gaussian NLL weighted by var^beta (Seitzer et al. 2022) - avoids the NLL ignoring
    hard pixels by inflating their variance. w: weight map (1 on missing pixels)."""
    var = logvar.exp()
    nll = 0.5 * (logvar + (target - mean) ** 2 / var)
    if beta > 0:
        nll = nll * var.detach() ** beta
    return (nll * w).sum() / w.sum().clamp_min(1)


def masked_l1(mean, target, w):
    return ((mean - target).abs() * w).sum() / w.sum().clamp_min(1)


def _grad(x):
    return x[..., 1:, :] - x[..., :-1, :], x[..., :, 1:] - x[..., :, :-1]


def gradient_loss(mean, target, w):
    gy, gx = _grad(mean)
    ty, tx = _grad(target)
    wy = torch.maximum(w[..., 1:, :], w[..., :-1, :])
    wx = torch.maximum(w[..., :, 1:], w[..., :, :-1])
    return (((gy - ty).abs() * wy).sum() + ((gx - tx).abs() * wx).sum()) / (wy.sum() + wx.sum()).clamp_min(1)


def tv_loss(mean, w):
    gy, gx = _grad(mean)
    return ((gy.abs() * w[..., 1:, :]).sum() + (gx.abs() * w[..., :, 1:]).sum()) / w.sum().clamp_min(1)


def fourier_loss(mean, target):
    """|log(1+|F(pred)|) - log(1+|F(gt)|)| on the whole patch: periodicity/texture consistency."""
    fp = torch.fft.rfft2(mean - mean.mean(dim=(-2, -1), keepdim=True), norm="ortho").abs()
    ft = torch.fft.rfft2(target - target.mean(dim=(-2, -1), keepdim=True), norm="ortho").abs()
    return (torch.log1p(fp) - torch.log1p(ft)).abs().mean()


def total_loss(mean, logvar, target, missing, cfg):
    w = missing
    parts = {"nll": beta_nll(mean, logvar, target, w, cfg.get("beta", 0.5)),
             "l1": masked_l1(mean, target, w)}
    if cfg.get("w_grad", 0):
        parts["grad"] = gradient_loss(mean, target, w)
    if cfg.get("w_tv", 0):
        parts["tv"] = tv_loss(mean, w)
    if cfg.get("w_fft", 0):
        parts["fft"] = fourier_loss(mean, target)
    weights = {"nll": cfg.get("w_nll", 1.0), "l1": cfg.get("w_l1", 1.0), "grad": cfg.get("w_grad", 0),
               "tv": cfg.get("w_tv", 0), "fft": cfg.get("w_fft", 0)}
    loss = sum(weights[k] * v for k, v in parts.items())
    return loss, {k: float(v.detach()) for k, v in parts.items()}
