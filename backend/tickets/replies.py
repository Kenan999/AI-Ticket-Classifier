"""Compatibility import: use backend.core.replies for new code."""
import importlib
import sys
sys.modules[__name__] = importlib.import_module("backend.core.replies")
