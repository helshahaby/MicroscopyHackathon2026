import numpy as np
import streamlit as st

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # app/ (for common.py)
from common import catalog, heat, image, page
from gapsense.masking.masks import FRACTIONS, PATTERNS, make_mask

page("Masking Laboratory", "Damage patterns built from the official starter-kit scar.py primitives, "
     "calibrated to a requested missing fraction. Mask convention: True / red = missing.")
cat = catalog()
file = st.session_state.get("selected_file", cat[cat.split == "test"].file.iloc[0])
files = list(cat.file)
file = st.selectbox("Image", files, index=files.index(file))
a = image(file)

c1, c2, c3 = st.columns(3)
pattern = c1.selectbox("Pattern", PATTERNS, index=0)
frac = c2.select_slider("Missing fraction", FRACTIONS + [0.5, 0.7, 0.9], value=0.6)
seed = c3.number_input("Seed (deterministic)", 0, 10**6, 0)
mask = make_mask(a.shape, pattern, frac, seed=int(seed))
st.session_state.update(mask_pattern=pattern, mask_frac=frac, mask_seed=int(seed), selected_file=file)

cols = st.columns(3)
cols[0].plotly_chart(heat(a, "ground truth (evaluation only)"), use_container_width=True)
cols[1].plotly_chart(heat(np.where(mask, np.nan, a), f"observed ({100*(1-mask.mean()):.1f} % measured)"),
                     use_container_width=True)
cols[2].plotly_chart(heat(mask.astype(float), f"missing mask ({100*mask.mean():.1f} %)", cmap="Reds", zmin=0, zmax=1),
                     use_container_width=True)

st.markdown("#### All patterns at this missing fraction")
grid = st.columns(4)
for i, p in enumerate(PATTERNS):
    m = make_mask(a.shape, p, frac, seed=int(seed))
    grid[i % 4].plotly_chart(heat(np.where(m, np.nan, a), f"{p} · {100*m.mean():.0f} %", height=230, colorbar=False),
                             use_container_width=True)
st.caption("Saved samples (prepare_data.py) contain ground truth, observed image, observation mask, missing mask "
           "and reconstruction input, in the official manifest.csv format.")
