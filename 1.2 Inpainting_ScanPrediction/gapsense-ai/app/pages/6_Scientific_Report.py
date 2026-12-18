import streamlit as st

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # app/ (for common.py)
from common import ROOT, page

page("Scientific Report", "Generated from the experiment outputs by experiments/make_report.py.")
rep = ROOT / "reports" / "REPORT.md"
if not rep.exists():
    st.warning("Run `python experiments/make_report.py` to generate the report.")
    st.stop()
text = rep.read_text(encoding="utf-8")
c1, c2 = st.columns(2)
c1.download_button("Download report (Markdown)", text.encode("utf-8"), "GapSense_AI_report.md", "text/markdown")
html = ROOT / "reports" / "REPORT.html"
if html.exists():
    c2.download_button("Download report (HTML, with figures)", html.read_bytes(), "GapSense_AI_report.html", "text/html")
# render with figures resolved from reports/figures
import re
parts = re.split(r"(!\[[^\]]*\]\([^)]+\))", text)
for p in parts:
    m = re.match(r"!\[([^\]]*)\]\(([^)]+)\)", p)
    if m:
        f = ROOT / "reports" / m.group(2)
        if f.exists():
            st.image(str(f), caption=m.group(1), use_container_width=True)
    elif p.strip():
        st.markdown(p)
