"""Detectability grid (offline probe; truth used only to put a tube in view)."""
import sys, numpy as np, temtwin, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
C2 = [(21.2,450e-9),(21.5,2125e-9),(22,5750e-9),(20,8750e-9)]
def c2_for(half):  # smallest beam covering 1.3x the FOV half-diagonal
    for c, r in C2:
        if r > 1.3*half*1.414: return c
    return 20
name = sys.argv[1]; samp=open(f"../ext/tem_cnt_data/train/{name}.toml").read()
scope,truth=temtwin.open(f"train-{name}",samples=[samp],n=512,seed=0)
ts=truth.tubes(-20e-6,-20e-6,20e-6,20e-6)
ts=[t for t in ts if t["bundle"]==0 and t["length"]>150e-9]
t=sorted(ts,key=lambda t:t["outer"])[len(ts)//2]
mid=(np.array(t["a"])+t["b"])[:2]/2; scope.move_to(*mid)
mags=[10000,20000,40000,80000,150000]; focs=[-2e-7,-1e-6,-3e-6]
fig,ax=plt.subplots(len(focs),len(mags),figsize=(4*len(mags),4*len(focs)))
for i,foc in enumerate(focs):
    for j,mag in enumerate(mags):
        dx=20e-6/mag; c2=c2_for(dx*256)
        scope.set({"mag":mag,"obj.focus":foc,"c2":c2}); f=scope.acquire(0.5)
        o=truth.obs(); c=np.array([o["obs.view_x"],o["obs.view_y"]])
        # crop a 128 px window centred on the tube midpoint
        p=((mid-c)/f.dx+256).astype(int); s=64
        crop=f.data[max(p[1]-s,0):p[1]+s, max(p[0]-s,0):p[0]+s]
        ax[i,j].imshow(crop,cmap="gray"); ax[i,j].set_title(f"{mag/1e3:.0f}kx dx={dx*1e9:.2f}nm foc={foc*1e6:.1f}um e/px={f.data.mean():.0f}",fontsize=8); ax[i,j].axis("off")
fig.suptitle(f"{name}: tube outer {t['outer']*1e9:.2f} nm, walls {len(t['walls'])}")
plt.tight_layout(); plt.savefig(f"experiments/probe/probe3_{name}.png",dpi=55)
