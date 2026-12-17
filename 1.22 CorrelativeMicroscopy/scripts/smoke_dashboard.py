"""Execute every dashboard page headlessly with Streamlit AppTest and report exceptions."""
import sys
from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
mat = sys.argv[1] if len(sys.argv) > 1 else "brass"
ok = True
for view in ["overview", "explorer", "demo1", "demo2", "demo3", "cross", "validation", "reports"]:
    code = f"""
import sys
sys.path.insert(0, r"{ROOT / 'dashboard'}"); sys.path.insert(0, r"{ROOT}")
import streamlit as st
st.session_state['material'] = '{mat}'
from views import {view}
{view}.render()
"""
    at = AppTest.from_string(code, default_timeout=180).run()
    errs = [e.value for e in at.exception]
    print(f"{view:9s}", "OK" if not errs else f"EXCEPTION: {errs[0][:400]}",
          f"| charts={len(at.get('plotly_chart'))} tables={len(at.dataframe)} metrics={len(at.metric)}")
    ok &= not errs
sys.exit(0 if ok else 1)
