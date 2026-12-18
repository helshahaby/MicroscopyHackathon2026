import json

import streamlit as st

from common import ROOT, badge, catalog, csv, kpi, page

page("GapSense AI", "Uncertainty-aware microscopy inpainting and autonomous scan planning · "
     "ML for Microscopy Hackathon 2026, Challenge 1.2 'Fill the Gaps'")

st.markdown(
    badge("measured data", "meas") + badge("model output", "model") + badge("evaluation only", "eval")
    + badge("synthetic", "synth"), unsafe_allow_html=True)
st.markdown("""
**Closed loop:** observe a partial scan → reconstruct the gaps → estimate per-pixel uncertainty →
choose the next scan lines within a budget → measure → reconstruct again.  Ground truth is used only by
the evaluation simulator (red badge) to reveal requested lines and compute metrics.
""")

cat = catalog()
c = st.columns(4)
kpi(c[0], "images (Zenodo 24306933)", f"{len(cat)}")
kpi(c[1], "sequences / sessions", f"{cat.sequence.nunique()}")
kpi(c[2], "time-lapse frames", f"{int(cat.temporal.sum())}")
kpi(c[3], "test images (unseen)", f"{int((cat.split == 'test').sum())}")

summ = ROOT / "reports" / "headline.json"
if summ.exists():
    h = json.loads(summ.read_text())
    st.markdown("#### Headline results (test split, real SICM data)")
    c = st.columns(4)
    for col, (k, v) in zip(c, list(h.items())[:4]):
        kpi(col, k, v)

st.markdown("""
#### Pages
1. **Dataset Explorer**: browse every image, its sequence, split and metadata
2. **Masking Laboratory**: the official starter-kit damage types, calibrated to a missing fraction
3. **Reconstruction Studio**: baselines vs deep ensemble, error, uncertainty and 90 % intervals
4. **Autonomous Scan Planner**: line priorities, sequential acquisition, strategy comparison
5. **Benchmark Laboratory**: all methods on identical test masks, calibration, ablations
6. **Scientific Report**: methodology, results and limitations as a downloadable document
""")
st.info("The official dataset contains SICM images only. STEM-specific constraints are demonstrated on "
        "clearly labelled synthetic lattices.")
