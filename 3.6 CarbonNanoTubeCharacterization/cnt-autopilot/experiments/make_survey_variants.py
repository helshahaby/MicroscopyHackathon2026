"""Labelled TRAINING frames for candidate survey settings, at exactly the stage positions of the existing
calibration survey frames (outputs/calib/<sid>_<j>_survey.npz), so settings are compared on the same specimen areas.

python experiments/make_survey_variants.py S1 S2 ...  -> outputs/calib/<sid>_<j>_<variant>.npz
"""
import glob, json, sys
import numpy as np
from pathlib import Path
from cnt_autopilot.data.samples import get_sample
from cnt_autopilot.evaluation.oracle import open_with_oracle
from cnt_autopilot.simulator.controller import Imaging

VARIANTS = [Imaging("survey_fast", 20_000, -4e-6, 0.25), Imaging("survey_wide", 10_000, -6e-6, 0.5), Imaging("survey_wide_fast", 10_000, -6e-6, 0.25)]
out = Path("outputs/calib")
for sid in sys.argv[1:]:
    srcs = sorted(glob.glob(f"outputs/calib/{sid}_*_survey.npz"))
    todo = [(f, im) for f in srcs for im in VARIANTS if not (out / Path(f).name.replace("_survey.npz", f"_{im.name}.npz")).exists()]
    if not todo:
        continue
    ctl, orc = open_with_oracle(get_sample("train", sid), seed=0)
    for f, im in todo:
        stage = json.loads(str(np.load(f)["meta"]))["stage"]
        ctl.move_to(*stage)
        o = ctl.acquire(im); c = orc.view_centre()
        meta = {"sid": sid, "kind": "variant", "imaging": im.name, "dx": o.dx, "stage": o.stage, "view": c.tolist(),
                "tubes": [{k: t[k] for k in ("id", "strand", "bundle", "outer_nm", "inner", "walls", "length", "pa", "pb")} for t in orc.in_view(o, c)]}
        np.savez_compressed(out / Path(f).name.replace("_survey.npz", f"_{im.name}.npz"), image=o.image.astype(np.float16), meta=json.dumps(meta))
    print(sid, "done", len(todo), "frames; wall", round(ctl.wall_s, 1), flush=True)
