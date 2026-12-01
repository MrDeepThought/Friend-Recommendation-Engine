"""The friend-recommendation demo (spec 09).

Run it with a serving bundle::

    FBLP_BACKEND=local FBLP_BUNDLE_DIR=artifacts/serving/<run_id> \
        uv run streamlit run app/streamlit_app.py

or against a running API with ``FBLP_BACKEND=api``. The settings are listed in
:mod:`fblp.demo.client`.
"""

import sys
from pathlib import Path

# Streamlit adds this folder to the path when it runs the script; the test runner doesn't.
APP_DIR = str(Path(__file__).resolve().parent)
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

# fblp is imported before anything imports torch, so that the MPS fallback takes effect.
import fblp  # noqa: E402, F401  # isort: skip

import streamlit as st  # noqa: E402
from views import about, benchmarks, common, compare, recommend  # noqa: E402

st.set_page_config(page_title="Friend recommendation demo", layout="wide")
st.title("Who should this account follow?")
st.caption("Portfolio demo on an anonymised sample graph.")

client, models, problem = common.connect()
settings = common.sidebar(client, models) if client else None

tabs = st.tabs(["Recommend", "Compare models", "Benchmarks", "About"])
with tabs[0]:
    if problem:
        st.error(problem)
    else:
        recommend.render(client, models, settings)
with tabs[1]:
    if problem:
        st.error(problem)
    else:
        compare.render(client, models, settings)
with tabs[2]:
    served = next((m for m in models if settings and m["run_id"] == settings.model), None)
    benchmarks.render(served)
with tabs[3]:
    about.render()
