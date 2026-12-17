"""Low-mag visibility of a known thin tube (offline; truth only places it)."""
import sys, numpy as np, temtwin, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
name=sys.argv[1]; samp=open(f"../ext/tem_cnt_data/train/{name}.toml").read()
scope,truth=temtwin.open(f"train-{name}",samples=[samp],n=512,seed=0)
ts=[t for t in truth.tubes(-20e-6,-20e-6,20e-6,20e-6) if t["length"]>250e-9]
pick=sorted(ts,key=lambda t:t["outer"])
rows=[pick[len(pick)//4], pick[len(pick)//2]]
cfgs=[(5000,-10e-6,21.5),(5000,-25e-6,21.5),(10000,-6e-6,21.5),(10000,-15e-6,21.5),(20000,-4e-6,21.5)]
fig,ax=plt.subplots(len(rows),len(cfgs),figsize=(4*len(cfgs),4.2*len(rows)))
for r,t in enumerate(rows):
    mid=(np.array(t["a"])+t["b"])[:2]/2; scope.move_to(*mid)
    for k,(mag,foc,c2) in enumerate(cfgs):
        scope.set({"mag":mag,"obj.focus":foc,"c2":c2}); f=scope.acquire(1.0)
        o=truth.obs(); c=np.array([o["obs.view_x"],o["obs.view_y"]])
        s=int(300e-9/f.dx); p=((mid-c)/f.dx+256).astype(int)
        crop=f.data[max(p[1]-s,0):p[1]+s, max(p[0]-s,0):p[0]+s]
        ax[r,k].imshow(crop,cmap="gray"); ax[r,k].axis("off")
        ax[r,k].set_title(f"{mag/1e3:.0f}kx {foc*1e6:.0f}um | d={t['outer']*1e9:.2f} bundle={t['bundle']!=0}",fontsize=8)
plt.tight_layout(); plt.savefig(f"experiments/probe/probe5_{name}.png",dpi=55)
