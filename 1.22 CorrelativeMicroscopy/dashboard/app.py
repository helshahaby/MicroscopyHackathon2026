"""MicroScope AI Copilot — interactive dashboard.   Launch:  streamlit run dashboard/app.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

st.set_page_config(page_title="MicroScope AI Copilot", layout="wide", page_icon="🔬")

from views import overview, explorer, demo1, demo2, demo3, cross, validation, reports  # noqa: E402

pages = [
    st.Page(overview.render, title="Overview", url_path="overview", default=True),
    st.Page(explorer.render, title="Dataset Explorer", url_path="explorer"),
    st.Page(demo1.render, title="Demo 1 — BSD vs AFM", url_path="demo1"),
    st.Page(demo2.render, title="Demo 2 — Find a Feature", url_path="demo2"),
    st.Page(demo3.render, title="Demo 3 — What Should I Measure Next?", url_path="demo3"),
    st.Page(cross.render, title="Cross-Material Analysis", url_path="cross"),
    st.Page(validation.render, title="Validation", url_path="validation"),
    st.Page(reports.render, title="Scientific Reports", url_path="reports"),
]
st.sidebar.markdown("### 🔬 MicroScope AI Copilot")
st.sidebar.caption("Find it · Measure it · Explain the evidence · Validate geometry · Decide what to measure next")
st.navigation(pages).run()
st.sidebar.divider()
st.sidebar.caption("Recommendations are advice to the operator; this tool does not control the microscope. "
                   "Scores are ranking heuristics, not probabilities.")
