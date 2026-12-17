"""Build ML feature tables (physics features + spectral images) for a synthetic set generated on the fly, a saved
synthetic set, or the official dev/test split.

    python scripts/build_features.py --gen 1000 --seed 2001 --out outputs/features/train.npz   # training set
    python scripts/build_features.py --set synth:outputs/synth/val --out outputs/features/val.npz
    python scripts/build_features.py --set dev  --out outputs/features/dev.npz
"""
import argparse, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def _feat(args):
    pid, didv, gate, cascade, level, profile = args
    from cascade_ai.features import physics_features, spectral_image
    f, _ = physics_features(didv, gate)
    return pid, f, spectral_image(didv, gate), spectral_image(didv, gate, calib="nominal"), cascade, level, profile


def _gen(item):
    from cascade_ai.synth import one
    name, level, prof, s = item
    pe = one(name, level, prof, s)
    return _feat((f"g{s}", pe["didv"], pe["gate"], name, level, prof))


def items_from_set(spec):
    from cascade_ai.data import setup_data
    setup_data()
    import cascade_hunters as ch
    if spec in ("dev", "test"):
        ans = ch.dev_answers() if spec == "dev" else {}
        for pid in ch.pseudo_ids(spec):
            pe = ch.load_pseudo(pid, spec)
            a = ans.get(pid, {})
            yield pid, pe["didv"], pe["gate"], a.get("cascade", ""), pe["meta"]["level"], a.get("profile", "")
    else:
        from cascade_ai.synth import load_set
        for r in load_set(spec[6:]):
            yield r["id"], r["didv"], r["gate"], r["cascade"], r["level"], r["profile"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set"); ap.add_argument("--gen", type=int); ap.add_argument("--seed", type=int, default=2001)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    t = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        if a.gen:
            from cascade_ai.synth import plan
            res = list(ex.map(_gen, plan(a.gen, a.seed), chunksize=16))
        else:
            res = list(ex.map(_feat, list(items_from_set(a.set)), chunksize=8))
    from cascade_ai.features import physics_features
    from cascade_ai.preprocess import WONG_BIAS
    _, names = physics_features(np.ones((188, 77)), np.arange(-38, 39.0), WONG_BIAS)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, ids=np.array([r[0] for r in res]), phys=np.stack([r[1] for r in res]),
                        img=np.stack([r[2] for r in res]).astype(np.float16), img_nom=np.stack([r[3] for r in res]).astype(np.float16),
                        cascade=np.array([r[4] for r in res]), level=np.array([r[5] for r in res]),
                        profile=np.array([r[6] for r in res]), names=np.array(names))
    print(f"{len(res)} items -> {a.out} in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
