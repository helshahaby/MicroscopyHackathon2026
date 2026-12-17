"""Stage-2 probe (offline, truth used only to locate a tube for inspection)."""
import sys, time, numpy as np, temtwin, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
name = sys.argv[1]; samp = open(f"ext/tem_cnt_data/train/{name}.toml").read()
scope, truth = temtwin.open(f"train-{name}", samples=[samp], n=512, seed=0)
scope.move_to(float(sys.argv[2])*1e-6, float(sys.argv[3])*1e-6)
scope.set({"mag": 5000, "obj.focus": -2e-5, "c2": 23.2})
f = scope.acquire(0.5)
o = truth.obs(); c = np.array([o["obs.view_x"], o["obs.view_y"]]); h = f.dx*256
tubes = truth.tubes(*(c-h), *(c+h))
print("survey: mean", f.data.mean(), "tubes in view", len(tubes), "strands", len({t['strand'] for t in tubes}))
fig, ax = plt.subplots(1, 3, figsize=(18, 6))
ax[0].imshow(f.data, cmap="gray", extent=np.array([c[0]-h, c[0]+h, c[1]+h, c[1]-h])*1e9)
for t in tubes: ax[0].plot(*np.array([t["a"], t["b"]]).T[:2]*1e9, lw=.5, c="r")
ax[0].set_title("survey 5kx")
t = max(tubes, key=lambda t: np.hypot(*(np.array(t['b'])-t['a'])[:2]))
mid = (np.array(t["a"])+t["b"])[:2]/2
print("tubes", len(tubes), flush=True); scope.move_to(*mid); print("moved to tube", flush=True)
for i, (foc, c2, exp) in enumerate([(-8e-8, 21.2, 1.0), (-5e-7, 21.2, 1.0)]):
    scope.set({"mag": 1e5, "obj.focus": foc, "c2": c2}); w = time.time(); t0 = scope.t
    g = scope.acquire(exp)
    print(f"zoom foc={foc} c2={c2}: mean {g.data.mean():.1f} std {g.data.std():.1f} dt {scope.t-t0:.2f} wall {time.time()-w:.1f}s dose_here {g.console['obs.dose_here']:.3g}")
    ax[1+i].imshow(g.data, cmap="gray"); ax[1+i].set_title(f"100kx foc {foc} ; tube outer {t['outer']*1e9:.2f} nm walls {len(t['walls'])} bundle {t['bundle']}")
    np.save(f"cnt-autopilot/experiments/probe/zoom_{name}_{i}.npy", g.data)
o = truth.obs(); print("view", o["obs.view_x"], o["obs.view_y"], "tube mid", mid)
plt.tight_layout(); plt.savefig(f"cnt-autopilot/experiments/probe/probe2_{name}.png", dpi=70)
