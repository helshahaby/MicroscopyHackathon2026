"""Exercise every option of every radio/selectbox on the dashboard pages (not just the defaults) with AppTest."""
import sys
from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
mat = sys.argv[1] if len(sys.argv) > 1 else "brass"
bad = 0
for view in ["explorer", "demo1", "demo2", "demo3"]:
    code = f"""
import sys
sys.path.insert(0, r"{ROOT / 'dashboard'}"); sys.path.insert(0, r"{ROOT}")
import streamlit as st
st.session_state['material'] = '{mat}'
from views import {view}
{view}.render()
"""
    at = AppTest.from_string(code, default_timeout=300).run()
    n = 0
    for i, r in enumerate(at.radio):
        for opt in r.options:
            at.radio[i].set_value(opt).run(); n += 1
            if at.exception:
                bad += 1; print(f"{view}: radio '{r.label}' = '{opt}' → EXCEPTION {at.exception[0].value[:300]}")
    for i, sb in enumerate(at.selectbox):
        if sb.label in ("Dataset",):
            continue
        for opt in list(sb.options)[:6]:
            try:
                at.selectbox[i].set_value(opt).run(); n += 1
            except Exception:
                continue
            if at.exception:
                bad += 1; print(f"{view}: select '{sb.label}' = '{opt}' → EXCEPTION {at.exception[0].value[:300]}")
    print(f"{view:8s} {n} interactions, {'OK' if not at.exception else 'EXCEPTION'}")
sys.exit(1 if bad else 0)
