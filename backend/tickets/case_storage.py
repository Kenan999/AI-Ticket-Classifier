"""Compatibility import: use backend.storage.case_storage for new code."""
import importlib
import sys
sys.modules[__name__] = importlib.import_module("backend.storage.case_storage")
