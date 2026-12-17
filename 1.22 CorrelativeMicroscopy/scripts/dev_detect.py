import sys, time, collections
sys.path.insert(0, ".")
import numpy as np
from src.ingestion.loaders import load_sample
from src.registration.plans import register_sample
from src.registration.workspace import build_stacks
from src.detection.discover import discover
m = sys.argv[1]
t = time.time(); s = load_sample(m); rs = register_sample(s, fast=True); st = build_stacks(s, rs)
print("loaded+registered+stacked", round(time.time() - t), "s")
for fn, gs in st.items():
    t = time.time(); d = discover(gs)
    c = collections.Counter(f.feature_type for f in d.features)
    print(f"== {fn} {len(d.features)} features in {time.time()-t:.0f}s", dict(c))
    print("   summary:", {k: v for k, v in d.summary.items()})
    big = sorted(d.features, key=lambda f: -f.area_px)[:6]
    for f in big:
        print(f"   {f.feature_id} {f.feature_type:32s} area={f.area_px*gs.pixel_um**2:.2f}um2 at {np.round(f.centroid_um,2)} det={f.detection_confidence:.2f} iou={f.stability_iou:.2f} cls={f.classification_confidence:.2f} anom={f.anomaly_score:.2f}")
