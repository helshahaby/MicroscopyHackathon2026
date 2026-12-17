"""Offline calibration dataset from TRAINING samples: frames + true tubes in view (pixel coords).

python experiments/make_calibration_set.py S1 S2 ...   -> outputs/calib/<sid>_<k>_<imaging>.npz
"""
import json, sys, numpy as np
from pathlib import Path
from cnt_autopilot.data.samples import get_sample
from cnt_autopilot.evaluation.oracle import open_with_oracle
from cnt_autopilot.simulator.controller import SURVEY, ZOOM, ZOOM_HI

out = Path("outputs/calib"); out.mkdir(parents=True, exist_ok=True)
N_TARGET, N_RANDOM = 6, 4
for sid in sys.argv[1:]:
    s = get_sample("train", sid)
    ctl, orc = open_with_oracle(s, seed=0)
    rng = np.random.default_rng(int(sid[1:]))
    st = orc.strands(-30e-6, -30e-6, 30e-6, 30e-6)
    keys = [k for k, v in st.items() if v["length"] > 120e-9]
    pick = [keys[i] for i in rng.choice(len(keys), size=min(N_TARGET, len(keys)), replace=False)]
    jobs = []
    for k in pick:
        pts = np.array(st[k]["pts"]); p = pts[rng.integers(len(pts))]
        jobs.append(("target", p, [SURVEY, ZOOM, ZOOM_HI]))
    for _ in range(N_RANDOM):
        jobs.append(("random", rng.uniform(-30e-6, 30e-6, 2), [SURVEY]))
    for j, (kind, p, ims) in enumerate(jobs):
        # small random offset so the tube is not always centred
        q = p + rng.normal(0, 15e-9, 2) if kind == "target" else p
        ctl.move_to(*q)
        for im in ims:
            o = ctl.acquire(im); c = orc.view_centre()
            tv = orc.in_view(o, c)
            meta = {"sid": sid, "kind": kind, "imaging": im.name, "dx": o.dx, "stage": o.stage, "view": c.tolist(),
                    "tubes": [{k2: (v if not isinstance(v, np.ndarray) else v.tolist()) for k2, v in t.items() if k2 in ("id", "strand", "bundle", "outer_nm", "inner", "walls", "length", "pa", "pb")} for t in tv]}
            np.savez_compressed(out / f"{sid}_{j:02d}_{im.name}.npz", image=o.image.astype(np.float16), meta=json.dumps(meta))
    print(sid, "done", len(jobs), "jobs; wall", round(ctl.wall_s, 1), "s; instrument", round(ctl.t, 1), "s", flush=True)
