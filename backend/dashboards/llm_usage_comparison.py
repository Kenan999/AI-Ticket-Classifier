"""Compatibility entrypoint; canonical Streamlit page: backend.ui.llm_usage_comparison."""
if __name__ == "__main__":
    import runpy
    runpy.run_module("backend.ui.llm_usage_comparison", run_name="__main__")
else:
    import importlib
    import sys
    sys.modules[__name__] = importlib.import_module("backend.ui.llm_usage_comparison")
