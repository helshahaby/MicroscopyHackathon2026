"""Stage-2 probe: official dataset example, frame format, timing (wall + instrument), controls."""
import time, sys, numpy as np, temtwin
sample = open(sys.argv[1]).read()
scope, truth = temtwin.open("train-S1", samples=[sample], n=512, seed=0)
print("specimens:", scope.specimens()[-3:], "console obs.specimen", scope.console()["obs.specimen"])
print("defaults:", {k: temtwin.CONTROLS[k][1] for k in ("ht","mag","exposure","c2","obj.focus","c1","obj.ap")})
c = scope.console(); print("console keys:", sorted(c))
print("t0", scope.t)
for mag in [2000, 5000, 20000, 100000]:
    scope.set("mag", mag)
    w = time.time(); t0 = scope.t
    f = scope.acquire(0.5)
    print(f"mag {mag:>7}: dx={f.dx*1e9:.3f} nm FOV={f.dx*512*1e6:.3f} um shape={f.data.shape} {f.data.dtype} mean={f.data.mean():.1f} std={f.data.std():.2f} "
          f"inst dt={scope.t-t0:.2f}s wall={time.time()-w:.1f}s dose_here={f.console['obs.dose_here']:.3g} defocus={f.console['obs.defocus']:.3g}")
    np.save(f"cnt-autopilot/experiments/probe/f_{mag}.npy", f.data)
t0 = scope.t; c = scope.move_to(5e-6, 0); print("move 5um took", scope.t - t0, "s; stage", c["obs.stage_x"], c["obs.stage_y"])
