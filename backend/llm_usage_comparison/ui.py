"""Compatibility import for the Streamlit comparison view."""
import importlib
import sys
sys.modules[__name__] = importlib.import_module("backend.ui.comparison_details")
