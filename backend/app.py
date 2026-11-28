"""Compatibility entry point for the Flask API.

The route implementation is in backend.api.app. Importing backend.app aliases
that same module so legacy tests and integrations can patch API dependencies.
"""
import importlib
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from backend.api.app import app
    app.run(host="127.0.0.1", port=int(os.getenv("BACKEND_PORT", "8001")), debug=False)
else:
    sys.modules[__name__] = importlib.import_module("backend.api.app")
