"""Isolated model and comparison fixtures for portable regression tests.

The real user's model shortlist and historical reports remain in ignored
``results/`` files and are never read or changed by these fixtures.
"""
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from backend.llms.classification_selection import DEFAULT_ACTIVE_MODEL_IDS

ACTIVE_MODEL_IDS = DEFAULT_ACTIVE_MODEL_IDS


def active_selection(testcase, directory):
    """Install the same three-model shortlist for every test checkout."""
    target = Path(directory) / "classification_selection.json"
    target.write_text(json.dumps({"model_ids": list(ACTIVE_MODEL_IDS)}), encoding="utf-8")
    override = patch("backend.llms.classification_selection.DEFAULT_PATH", target)
    override.start()
    testcase.addCleanup(override.stop)
    return target


def temporary_active_selection(testcase):
    temporary = tempfile.TemporaryDirectory()
    testcase.addCleanup(temporary.cleanup)
    return active_selection(testcase, temporary.name)


def functional_evidence(testcase, directory):
    """Synthetic chart inputs; do not use real or untracked evaluation data."""
    from backend.llm_usage_comparison.evidence import ALL_CHECKS, SOURCES
    from backend.llms.local_catalog import selection_options
    report = {"models": [
        {"model": item["model"], "checks": [
            {"name": check, "passed": True, "seconds": 0.1}
            for check in ALL_CHECKS
        ]} for item in selection_options()
    ]}
    target = Path(directory) / "model_comparison_fixture.json"
    target.write_text(json.dumps(report), encoding="utf-8")
    override = patch.dict(SOURCES, {name: target for name in SOURCES})
    override.start()
    testcase.addCleanup(override.stop)
    return target
