"""Compatibility entry point; dashboard implementation moved to backend.ui.llm_usage_comparison."""
if __name__ == "__main__":
    import runpy
    runpy.run_module("backend.ui.llm_usage_comparison", run_name="__main__")
else:
    import sys, importlib
    sys.modules[__name__] = importlib.import_module("backend.ui.llm_usage_comparison")
