import sys, json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fs=sys.argv[2:]; fig,ax=plt.subplots(1,len(fs),figsize=(7*len(fs),7))
for a,f in zip(np.atleast_1d(ax),fs):
    z=np.load(f); m=json.loads(str(z["meta"])); im=z["image"].astype(float)
    a.imshow(im,cmap="gray"); a.set_xlim(0,512); a.set_ylim(512,0)
    for t in m["tubes"]:
        (r0,c0),(r1,c1)=t["pa"],t["pb"]; a.plot([c0+6,c1+6],[r0,r1],lw=.6,c="r",alpha=.6)
    ds=sorted({(round(t["outer_nm"],2),len(t["walls"]),t["bundle"]!=0) for t in m["tubes"]})
    a.set_title(f"{f.split('/')[-1]} {m['imaging']} dx={m['dx']*1e9:.2f}\n{ds[:8]}",fontsize=8)
plt.tight_layout(); plt.savefig(sys.argv[1],dpi=60)
