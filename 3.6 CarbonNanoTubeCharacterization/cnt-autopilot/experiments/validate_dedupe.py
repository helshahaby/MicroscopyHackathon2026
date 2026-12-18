"""Validate cross-frame tube deduplication against the oracle on RECORDED frame sequences (training runs).

The frames and their cached measurements of finished runs are replayed in order into a fresh Population under each
(max_gap, max_turn) setting; decisions are held fixed, so only the merge rule varies. Every observed axis piece of
every evidence record is mapped to its true strand (oracle, offline):
  splits = evidence records - distinct strands they cover;  false merges = records spanning > 1 strand.

python experiments/validate_dedupe.py train S3,S21,S11
"""
import itertools, json, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import numpy as np
import cnt_autopilot.diameter.population as P
from cnt_autopilot.config import agent_config
from cnt_autopilot.data.samples import get_sample
from cnt_autopilot.diameter.calibration import p_detect
from cnt_autopilot.evaluation.oracle import open_with_oracle
from cnt_autopilot.simulator.session import FrameCache

split, sids = sys.argv[1], sys.argv[2].split(",")
cfg = agent_config()
ims = {im.name: im for im in (cfg.survey, cfg.zoom, cfg.zoom_hi)}
seqs = []
for sid in sids:
    s = get_sample(split, sid); cache = FrameCache(s, 0)
    _, orc = open_with_oracle(s, seed=0)
    for fj in sorted(Path(f"outputs/benchmark/{split}/{sid}").glob("*.json")):
        dec = json.loads(fj.read_text())["decisions"]
        frames = []
        for d in dec:
            k = cache.key(ims[d["imaging"]], d["x_um"] * 1e-6, d["y_um"] * 1e-6)
            o, m = cache.get(k, need_image=False), cache.get_meas(k)
            if o is not None and m is not None:
                frames.append((o, m))
        seqs.append((sid, fj.stem, orc, frames))
print("sequences:", [(a, b, len(f)) for a, b, _, f in seqs], flush=True)

def strand_of(orc, a, b, d):
    m = 0.5 * (a + b)
    st = orc.strands(m[0] - 60e-9, m[1] - 60e-9, m[0] + 60e-9, m[1] + 60e-9)
    st = {k: v for k, v in st.items() if abs(v["outer_nm"] - d) < 0.3 * d + 1.0}
    return min(st, key=lambda k: abs(st[k]["outer_nm"] - d)) if st else None

for gap, turn in itertools.product([200e-9, 350e-9, 500e-9, 700e-9, 1000e-9], [45.0, 60.0]):
    P.MAX_GAP_M, P.MAX_TURN_DEG = gap, turn
    tot = dict(records=0, strands=0, false_merge=0, unmapped=0)
    for sid, tag, orc, frames in seqs:
        pop = P.Population(detection=p_detect)
        for o, m in frames:
            pop.add_frame(o, m)
        ids = []
        for t in (t for t in pop.tubes if t.evidence):
            ss = {strand_of(orc, a, b, t.d_nm) for a, b in t.segs} - {None}
            tot["records"] += 1; tot["false_merge"] += len(ss) > 1; tot["unmapped"] += not ss
            ids.append(next(iter(ss)) if ss else None)
        tot["strands"] += len({i for i in ids if i is not None})
    split_n = tot["records"] - tot["unmapped"] - tot["strands"]
    print(f"max_gap={gap*1e9:5.0f} nm turn={turn:.0f}: evidence records {tot['records']:3d} | distinct strands {tot['strands']:3d} | "
          f"duplicates {split_n:3d} | false merges {tot['false_merge']:2d} | unmapped {tot['unmapped']}", flush=True)
