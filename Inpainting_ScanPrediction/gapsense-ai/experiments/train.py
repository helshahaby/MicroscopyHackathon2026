"""Train one ensemble member.

  python experiments/train.py --config config/sicm.yaml --member 0
  python experiments/train.py --config config/sicm.yaml --member 0 --set loss.w_grad=0 --set ensemble.out_dir=outputs/models/sicm_nograd

Every run writes its resolved config, seed, git-free provenance and training log next to the
checkpoint, so it can be reproduced exactly.
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import yaml

from gapsense.data.catalog import Normaliser, load_catalog, load_image
from gapsense.data.patches import MaskBank, PatchSampler
from gapsense.masking.masks import PATTERNS, make_mask
from gapsense.models.losses import total_loss
from gapsense.models.unet import ResUNet, normconv_prefill, pad_to


def set_key(cfg, dotted, value):
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    try:
        value = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        pass
    d[keys[-1]] = value


def build_data(cfg):
    """Returns train sampler and a fixed validation list [(x_norm, mask, prev_norm|None)]."""
    temporal = cfg["data"].get("temporal", False)
    if cfg["modality"] == "STEM":
        from gapsense.data.synthetic_stem import make_set
        tr, _ = make_set(cfg["data"].get("n_train", 400), 256, seed=cfg["data"].get("seed_train", 1))
        va, _ = make_set(cfg["data"].get("n_val", 24), 256, seed=cfg["data"].get("seed_val", 2))
        sampler = PatchSampler.from_arrays(list(tr))
        val_imgs = [(Normaliser.fit(a).fwd(a), None) for a in va]
    else:
        cat = load_catalog(ROOT / cfg["data"]["catalog"])
        tr = cat[cat.split == cfg["data"]["train_split"]]
        seqs = cfg["data"].get("sequences")
        if seqs:
            tr = tr[tr.sequence.isin(seqs)]
        if temporal:
            tr = tr[tr.temporal]
        sampler = PatchSampler(tr.itertuples(), temporal=temporal)
        va = cat[cat.split == cfg["data"]["val_split"]]
        key = {(r.sequence, r.frame): r for r in va.itertuples()}
        val_imgs = []
        for r in va.itertuples():
            prev = None
            if temporal:
                p = key.get((r.sequence, r.frame - 1))
                if p is None or not r.temporal:
                    continue
                prev = Normaliser.fit(load_image(p)).fwd(load_image(p))
            val_imgs.append((Normaliser.fit(load_image(r)).fwd(load_image(r)), prev))
    val = []
    for i, (x, prev) in enumerate(val_imgs):
        for j, p in enumerate(PATTERNS):
            for f in (0.2, 0.6):
                val.append((x, make_mask(x.shape, p, f, seed=10_000 + 100 * i + 10 * j + int(f * 10)), prev))
    return sampler, val


@torch.no_grad()
def validate(model, val, dev):
    model.eval()
    se, n = 0.0, 0
    nll = 0.0
    for x, mask, prev in val:
        obs = (~mask).astype(np.float32)
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32))[None, None].to(dev)
        xt, mt = pad_to(t(x * obs), model.multiple)[0], pad_to(t(obs), model.multiple)[0]
        pv = pad_to(t(prev), model.multiple)[0] if prev is not None else None
        mu, lv, _ = model(xt, mt, pv)
        H, W = x.shape
        mu, lv = mu[0, 0, :H, :W].float().cpu().numpy(), lv[0, 0, :H, :W].float().cpu().numpy()
        e = (mu - x)[mask]
        se += float((e ** 2).sum())
        nll += float((0.5 * (lv[mask] + e ** 2 / np.exp(lv[mask]))).sum())
        n += int(mask.sum())
    model.train()
    return se / max(n, 1), nll / max(n, 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--member", type=int, default=0)
    ap.add_argument("--set", action="append", default=[], help="override, e.g. loss.w_grad=0")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(open(ROOT / a.config))
    for s in a.set:
        k, v = s.split("=", 1)
        set_key(cfg, k, v)
    seed = 1000 + a.member
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = ROOT / cfg["ensemble"]["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    bank = MaskBank.get(ROOT / cfg["masks"]["bank"], n=cfg["masks"]["bank_size"], size=cfg["train"]["patch"],
                        fmin=cfg["masks"]["fmin"], fmax=cfg["masks"]["fmax"])
    sampler, val = build_data(cfg)
    temporal = cfg["data"].get("temporal", False)
    mk = dict(n_prev=1 if temporal else 0, base=cfg["model"]["base"], depth=cfg["model"]["depth"],
              attention=cfg["model"]["attention"], prefill=cfg["model"].get("prefill", "normconv"))
    model = ResUNet(**mk).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    T = cfg["train"]
    opt = torch.optim.AdamW(model.parameters(), lr=T["lr"], weight_decay=T["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=T["lr"], total_steps=T["iters"], pct_start=0.05)
    use_amp = T.get("amp", True) and dev.type == "cuda"
    print(f"[{cfg['name']} m{a.member}] {n_params/1e6:.2f} M params, {len(sampler.imgs)} train images, "
          f"{len(val)} val cases, device={dev}", flush=True)

    log, best, t0 = [], (np.inf, None), time.time()
    best_path = out_dir / f"member_{a.member}.pt"
    for it in range(1, T["iters"] + 1):
        X, Pv = sampler.sample(rng, T["batch"], T["patch"])
        M = bank.sample(rng, T["batch"])[:, None]
        x = torch.from_numpy(X).to(dev)
        miss = torch.from_numpy(M.astype(np.float32)).to(dev)
        obs = 1 - miss
        pv = None
        if temporal:
            pv = torch.from_numpy(Pv).to(dev)
            # half the time the previous frame is itself a reconstruction from a partial scan
            sel = torch.rand(pv.shape[0], 1, 1, 1, device=dev) < 0.5
            pm = 1 - torch.from_numpy(bank.sample(rng, T["batch"])[:, None].astype(np.float32)).to(dev)
            pv = torch.where(sel, normconv_prefill(pv * pm, pm), pv)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
            mu, lv, _ = model(x * obs, obs, pv)
        loss, parts = total_loss(mu.float(), lv.float(), x, miss, cfg["loss"])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if it % T["val_every"] == 0 or it == T["iters"]:
            vmse, vnll = validate(model, val, dev)
            log.append(dict(iter=it, loss=float(loss.detach()), **parts, val_mse=vmse, val_nll=vnll,
                            lr=sched.get_last_lr()[0], sec=time.time() - t0))
            print(f"  it {it:5d} loss {float(loss.detach()):.4f} val_mse {vmse:.3e} val_nll {vnll:.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
            if vmse < best[0]:
                best = (vmse, it)
                torch.save(dict(state_dict=model.state_dict(), model_kwargs=mk, config=cfg, seed=seed,
                                member=a.member, iter=it, val_mse=vmse, n_params=n_params), best_path)
    (out_dir / f"member_{a.member}_log.json").write_text(json.dumps(
        dict(config=cfg, seed=seed, best_iter=best[1], best_val_mse=best[0], n_params=n_params,
             torch=torch.__version__, log=log), indent=1, default=str))
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg))
    print(f"[done] best val_mse {best[0]:.3e} at it {best[1]} -> {best_path}", flush=True)


if __name__ == "__main__":
    main()
