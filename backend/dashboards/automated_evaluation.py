"""Compatibility entrypoint; canonical Streamlit page: backend.ui.automated_evaluation."""
if __name__ == "__main__":
    import runpy
    runpy.run_module("backend.ui.automated_evaluation", run_name="__main__")
else:
    import importlib
    import sys
    sys.modules[__name__] = importlib.import_module("backend.ui.automated_evaluation")
