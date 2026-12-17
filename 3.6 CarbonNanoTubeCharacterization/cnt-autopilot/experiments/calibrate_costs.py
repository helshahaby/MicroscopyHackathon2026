"""Measure instrument-time costs of actions on the live simulator (feeds the replay time model)."""
import json, numpy as np
from cnt_autopilot.data.samples import get_sample
from cnt_autopilot.evaluation.oracle import open_with_oracle
from cnt_autopilot.simulator.controller import SURVEY, ZOOM, ZOOM_HI, travel_time
ctl, orc = open_with_oracle(get_sample("train", "S4"), seed=0)
res = {"moves": [], "acquire": {}}
for d in [0.1e-6, 0.5e-6, 2e-6, 10e-6, 50e-6]:
    x0, y0 = ctl.stage; dt = ctl.move_to(x0 + d, y0)
    res["moves"].append((d, dt, travel_time((x0, y0), (x0 + d, y0))))
    c = orc.view_centre(); print(f"move {d*1e6:6.1f} um: {dt:.3f} s (model {travel_time((x0,y0),(x0+d,y0)):.3f}); view-stage offset {np.subtract(c, ctl.stage)*1e9} nm")
for im in [SURVEY, ZOOM, ZOOM_HI]:
    ts = []
    for k in range(3):
        t0 = ctl.t; ctl.set_imaging(im); ts_set = ctl.t - t0
        t0 = ctl.t; o = ctl.acquire(); ts.append(ctl.t - t0)
    res["acquire"][im.name] = {"set": ts_set, "acquire": ts, "e_per_px": float(o.image.mean()), "dose_rate": o.dose_rate}
    print(im.name, "set", round(ts_set, 4), "acquire", np.round(ts, 3), "e/px", o.image.mean(), "dx", o.dx)
print("time by kind", ctl.time_by_kind())
json.dump(res, open("outputs/cost_calibration.json", "w"), indent=1)
