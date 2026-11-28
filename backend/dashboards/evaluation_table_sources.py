"""Compatibility entrypoint; canonical Streamlit page: backend.ui.evaluation_table_sources."""
if __name__ == "__main__":
    import runpy
    runpy.run_module("backend.ui.evaluation_table_sources", run_name="__main__")
else:
    import importlib
    import sys
    sys.modules[__name__] = importlib.import_module("backend.ui.evaluation_table_sources")
