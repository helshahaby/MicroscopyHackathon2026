"""Run the calibration-aware matcher over a set and cache the 86 profile scores + fitted nuisances per item.

    python scripts/run_matcher.py --set synth:outputs/synth/val --out outputs/scores/val_matcher.npz
    python scripts/run_matcher.py --set dev  --out outputs/scores/dev_matcher.npz
    python scripts/run_matcher.py --set test --out outputs/scores/test_matcher.npz
"""
import argparse, json, sys, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

_M = None


def _init(kw):
    global _M
    from cascade_ai.matcher import Matcher
    _M = Matcher(**kw)


def _work(item):
    pid, didv, gate = item
    out = _M.fit(didv, gate)
    return pid, out["scores"], out["stage1"], out["nuisance"]


def iter_set(spec):
    from cascade_ai.data import setup_data
    setup_data()
    import cascade_hunters as ch
    if spec in ("dev", "test"):
        for pid in ch.pseudo_ids(spec):
            pe = ch.load_pseudo(pid, spec)
            yield pid, pe["didv"], pe["gate"]
    elif spec.startswith("synth:"):
        from cascade_ai.synth import load_set
        for r in load_set(spec[6:]):
            yield r["id"], r["didv"], r["gate"]
    else:
        raise ValueError(spec)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--topk", type=int, default=12)
    a = ap.parse_args()
    items = list(iter_set(a.set))
    t = time.time()
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(dict(topk=a.topk),)) as ex:
        res = list(ex.map(_work, items, chunksize=4))
    ids = [r[0] for r in res]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, ids=np.array(ids), scores=np.stack([r[1] for r in res]), stage1=np.stack([r[2] for r in res]),
             nuisance=np.array(json.dumps([r[3] for r in res])))
    print(f"{len(ids)} items in {time.time() - t:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
