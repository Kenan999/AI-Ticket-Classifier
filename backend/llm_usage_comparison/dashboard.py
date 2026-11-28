"""Compatibility entry point; dashboard implementation moved to backend.ui.settings."""
if __name__ == "__main__":
    import runpy
    runpy.run_module("backend.ui.settings", run_name="__main__")
else:
    import sys, importlib
    sys.modules[__name__] = importlib.import_module("backend.ui.settings")
