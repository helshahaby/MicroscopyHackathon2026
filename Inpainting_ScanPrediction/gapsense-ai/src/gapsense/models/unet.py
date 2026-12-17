"""Mask-aware residual U-Net with a heteroscedastic (mean + log-variance) head.

Inputs (all normalised to ~[0,1]):
  x_obs  : observed image with missing pixels set to 0
  m_obs  : 1 = measured, 0 = missing
  prev   : optional previous frame(s) (temporal model only; past frames only)

Internally the network first computes a parameter-free *normalised-convolution* pre-fill
(multi-scale masked average of the measured pixels) and learns a residual on top of it, so it
starts from an interpolation-quality estimate and only has to learn the correction.
The output mean is projected onto the measurements: measured pixels are returned exactly.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def normconv_prefill(x, m, levels=7, eps=1e-3):
    """Coarse-to-fine masked average. x, m: (B,1,H,W). Returns a fully filled image."""
    H, W = x.shape[-2:]
    fill = None
    xm = x * m
    for k in reversed(range(levels)):
        f = 2 ** k
        if f > 1:
            num = F.avg_pool2d(xm, f, f, ceil_mode=True)
            den = F.avg_pool2d(m, f, f, ceil_mode=True)
            num = F.interpolate(num, size=(H, W), mode="bilinear", align_corners=False)
            den = F.interpolate(den, size=(H, W), mode="bilinear", align_corners=False)
        else:
            num, den = xm, m
        est = num / den.clamp_min(eps)
        ok = (den > eps).float()
        fill = est if fill is None else ok * est + (1 - ok) * fill
    return m * x + (1 - m) * fill


class ResBlock(nn.Module):
    def __init__(self, cin, cout, groups=8):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n1 = nn.GroupNorm(min(groups, cout), cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(min(groups, cout), cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = F.silu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        return F.silu(h + self.skip(x))


class SelfAttention(nn.Module):
    """Optional global attention at the bottleneck (cheap there: H/16 x W/16 tokens)."""
    def __init__(self, c, heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(8, c)
        self.attn = nn.MultiheadAttention(c, heads, batch_first=True)

    def forward(self, x):
        B, C, H, W = x.shape
        t = self.norm(x).flatten(2).transpose(1, 2)
        a, _ = self.attn(t, t, t, need_weights=False)
        return x + a.transpose(1, 2).reshape(B, C, H, W)


class ResUNet(nn.Module):
    def __init__(self, n_prev=0, base=32, depth=4, attention=True, logvar_min=-14.0, logvar_max=2.0,
                 prefill="normconv"):
        super().__init__()
        self.prefill = prefill
        self.n_prev, self.depth = n_prev, depth
        self.logvar_min, self.logvar_max = logvar_min, logvar_max
        cin = 3 + n_prev                      # x_obs, mask, prefill, prev...
        ch = [base * 2 ** i for i in range(depth)]
        self.inc = ResBlock(cin, ch[0])
        self.down = nn.ModuleList([ResBlock(ch[i - 1], ch[i]) for i in range(1, depth)])
        self.mid = ResBlock(ch[-1], ch[-1])
        self.attn = SelfAttention(ch[-1]) if attention else nn.Identity()
        self.up = nn.ModuleList([ResBlock(ch[i] + ch[i - 1], ch[i - 1]) for i in reversed(range(1, depth))])
        self.head = nn.Conv2d(ch[0], 2, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[1] = -6.0          # start with small variance

    @property
    def multiple(self):
        return 2 ** (self.depth - 1)

    def forward(self, x_obs, m_obs, prev=None):
        with torch.no_grad(), torch.autocast(x_obs.device.type, enabled=False):   # fp32 solve
            fn = {"harmonic": harmonic_prefill, "harmonic_cg": harmonic_cg}.get(self.prefill, normconv_prefill)
            pre = fn(x_obs.float(), m_obs.float())
        inp = [x_obs * m_obs, m_obs, pre]
        if self.n_prev:
            inp.append(prev)
        h = self.inc(torch.cat(inp, 1))
        skips = [h]
        for blk in self.down:
            h = blk(F.max_pool2d(h, 2))
            skips.append(h)
        h = self.attn(self.mid(h))
        for blk, s in zip(self.up, reversed(skips[:-1])):
            h = F.interpolate(h, size=s.shape[-2:], mode="bilinear", align_corners=False)
            h = blk(torch.cat([h, s], 1))
        out = self.head(h).float()
        mean_free = pre + out[:, :1]
        logvar = out[:, 1:2].clamp(self.logvar_min, self.logvar_max)
        mean = m_obs * x_obs + (1 - m_obs) * mean_free       # hard data consistency
        return mean, logvar, pre


def pad_to(x, mult):
    H, W = x.shape[-2:]
    ph, pw = (-H) % mult, (-W) % mult
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect" if (ph < H and pw < W) else "replicate")
    return x, (H, W)


def harmonic_prefill(x, m, levels=5, iters=40, eps=1e-3, thr=1e-3):
    """Multigrid Laplace (membrane) inpainting: solves Laplace(u)=0 in the gaps with the measured
    pixels as boundary values. Behaves like linear interpolation across line gaps but works for any
    mask shape. Coarse-to-fine: the solution at each scale initialises the next finer scale.
    Each Jacobi step is pad + one 3x3 conv + addcmul (few kernel launches)."""
    k = torch.ones(1, 1, 3, 3, device=x.device, dtype=x.dtype) / 8.0
    k[..., 1, 1] = 0.0                                                # 8-neighbour mean
    xs, ms = [x * m], [m]
    for _ in range(levels - 1):
        num = F.avg_pool2d(xs[-1], 2, 2, ceil_mode=True)
        den = F.avg_pool2d(ms[-1], 2, 2, ceil_mode=True)
        ms.append((den > thr).to(x.dtype))
        xs.append(torch.where(den > thr, num / den.clamp_min(eps), torch.zeros_like(num)) * ms[-1])
    u = None
    for lx, lm in zip(reversed(xs), reversed(ms)):
        if u is None:
            u = normconv_prefill(lx, lm)
        else:
            u = F.interpolate(u, size=lx.shape[-2:], mode="bilinear", align_corners=False)
        a, b = lm * lx, 1 - lm
        u = torch.addcmul(a, b, u)
        for _ in range(iters):
            u = torch.addcmul(a, b, F.conv2d(F.pad(u, (1, 1, 1, 1), mode="replicate"), k))
    return m * x + (1 - m) * u


def _laplacian(u, k8, deg):
    """Unnormalised 8-neighbour graph Laplacian with zero padding (symmetric operator)."""
    return deg * u - F.conv2d(u, k8, padding=1)


def harmonic_cg(x, m, iters=40, warm_iters=20):
    """Laplace inpainting solved by batched conjugate gradients on the missing pixels
    (Dirichlet data = measured pixels), warm-started from the multigrid solution.
    Converges far faster than Jacobi for wide gaps."""
    k8 = torch.ones(1, 1, 3, 3, device=x.device, dtype=x.dtype)
    k8[..., 1, 1] = 0.0
    deg = F.conv2d(torch.ones_like(x[:1]), k8, padding=1)
    miss = 1 - m
    u = harmonic_prefill(x, m, levels=6, iters=warm_iters)
    # residual of L u = 0 restricted to missing pixels
    r = -_laplacian(u, k8, deg) * miss
    p = r.clone()
    rs = (r * r).sum(dim=(1, 2, 3), keepdim=True)
    for _ in range(iters):
        Ap = _laplacian(p, k8, deg) * miss
        alpha = rs / (p * Ap).sum(dim=(1, 2, 3), keepdim=True).clamp_min(1e-20)
        u = u + alpha * p
        r = r - alpha * Ap
        rs_new = (r * r).sum(dim=(1, 2, 3), keepdim=True)
        p = r + (rs_new / rs.clamp_min(1e-30)) * p
        rs = rs_new
    return m * x + miss * u
