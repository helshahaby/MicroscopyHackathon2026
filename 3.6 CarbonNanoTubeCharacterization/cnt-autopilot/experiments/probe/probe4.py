"""Survey-setting probe at full frame (offline; truth only overlays where tubes are)."""
import sys, time, numpy as np, temtwin, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
name=sys.argv[1]; x,y=float(sys.argv[2])*1e-6,float(sys.argv[3])*1e-6
samp=open(f"../ext/tem_cnt_data/train/{name}.toml").read()
scope,truth=temtwin.open(f"train-{name}",samples=[samp],n=512,seed=0)
scope.move_to(x,y)
cfgs=[(10000,-6e-6,21.5),(10000,-12e-6,21.5),(20000,-3e-6,21.5),(20000,-6e-6,21.5),(30000,-3e-6,21.2),(40000,-2e-6,21.2)]
fig,ax=plt.subplots(2,3,figsize=(21,14))
for a,(mag,foc,c2) in zip(ax.ravel(),cfgs):
    scope.set({"mag":mag,"obj.focus":foc,"c2":c2}); w=time.time(); f=scope.acquire(0.5); w=time.time()-w
    o=truth.obs(); c=np.array([o["obs.view_x"],o["obs.view_y"]]); h=f.dx*256
    a.imshow(f.data,cmap="gray",extent=np.array([c[0]-h,c[0]+h,c[1]+h,c[1]-h])*1e9)
    ts=truth.tubes(*(c-h),*(c+h))
    for t in ts: a.plot(*np.array([t["a"],t["b"]]).T[:2]*1e9,lw=.4,c="r",alpha=.5)
    a.set_xlim((c[0]-h)*1e9,(c[0]+h)*1e9); a.set_ylim((c[1]+h)*1e9,(c[1]-h)*1e9)
    a.set_title(f"{mag/1e3:.0f}kx foc {foc*1e6:.0f}um: {len({t['strand'] for t in ts})} strands, wall {w:.1f}s")
plt.tight_layout(); plt.savefig(f"experiments/probe/probe4_{name}.png",dpi=45)
