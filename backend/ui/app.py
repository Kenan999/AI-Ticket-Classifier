"""Shared Streamlit navigation for the existing AI Operations dashboards."""
from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.environment_config import apply_project_env
apply_project_env()

st.set_page_config(page_title="AI Operations", layout="wide")
# Anchor only the navigation to the viewport. The native header and sidebar
# keep their original layout, full height, collapse control, and resize behavior.
# Use semantic hooks instead of generated Streamlit class names.
st.html("""<style>
@media screen {
    [data-testid="stTopNav"] {
        position: fixed;
        top: 1.875rem;
        left: 50%;
        transform: translate(-50%, -50%);
        /* A definite width prevents overflow measurement from shrinking to "2 more". */
        width: 35rem;
        justify-content: center;
        max-width: calc(100% - 8rem);
        margin: 0;
    }
    [data-testid="stToolbar"] > div > div:last-child {
        margin-left: auto;
    }
}
</style>""")

page = st.navigation(
    [
        st.Page(str(Path(__file__).resolve().with_name("evaluation.py")), title="Evaluation", default=True),
        st.Page(str(Path(__file__).resolve().with_name("observation.py")), title="Observation", url_path="observation"),
        st.Page(str(Path(__file__).resolve().with_name("llm_usage_comparison.py")), title="LLM Configuration Results", url_path="llm-configuration-results"),
        st.Page(str(Path(__file__).resolve().with_name("settings.py")), title="LLM Configuration", url_path="llm-configuration"),
    ],
    position="top",
)
from backend.observation.integration import install_evaluation

install_evaluation()
page.run()
