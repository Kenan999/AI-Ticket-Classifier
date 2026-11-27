"""Render the actual AI Operations pages to catch import/runtime UI failures.

These lightweight page-level checks are intentionally distinct from backend
unit tests: they exercise Streamlit scripts without sending provider requests,
starting a server, or changing customer ticket/Observation databases.
"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

PROJECT = Path(__file__).resolve().parents[2]
PAGES = ("evaluation", "observation", "llm_usage_comparison", "settings")


class AIOperationsPageSmokeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        folder = Path(temporary.name)
        env = patch.dict(os.environ, {
            "OBSERVATION_DB_PATH": str(folder / "observations.sqlite3"),
            "EVALUATION_DB_PATH": str(folder / "evaluation.sqlite3"),
            "EVALUATION_SWEEP_DB_PATH": str(folder / "sweeps.sqlite3"),
            "EVALUATION_SWEEP_RESULTS_DIR": str(folder / "sweep-results"),
        })
        env.start()
        self.addCleanup(env.stop)

    def test_every_navigation_page_renders_without_python_exception(self):
        for page in PAGES:
            with self.subTest(page=page):
                app = AppTest.from_file(
                    str(PROJECT / "backend" / "ui" / (page + ".py")),
                    default_timeout=20,
                ).run()
                self.assertFalse(app.exception, f"{page} failed: {app.exception}")

    def test_comparison_results_shows_only_three_selected_models(self):
        from backend.llm_usage_comparison.evidence import (
            PHASES, SCENARIOS, display_cells, load_evidence, summarize, winners,
        )
        from backend.llm_usage_comparison.simulator import available_models
        models = available_models()
        self.assertEqual([model["model"] for model in models], [
            "gemini-3.5-flash-lite", "gpt-4.1",
            "mlx-community/gemma-3-text-4b-it-4bit",
        ])
        app = AppTest.from_file(
            str(PROJECT / "backend" / "ui" / "llm_usage_comparison.py"),
            default_timeout=20,
        ).run()
        self.assertFalse(app.exception)
        self.assertTrue(any("3 active LLMs" in item.value for item in app.caption))
        self.assertEqual(len(app.get("vega_lite_chart")), 1)
        for scenario in SCENARIOS:
            with self.subTest(scenario=scenario):
                rows = summarize(models, load_evidence(), scenario)
                self.assertEqual(len(rows), 3)
                cells = display_cells(rows, PHASES, picked_winners=winners(rows))
                self.assertEqual(len(cells), 9)
                self.assertEqual({row["Model"] for row in cells},
                                 {model["label"] for model in models})

    def test_observation_models_and_limits_view_renders(self):
        app = AppTest.from_file(
            str(PROJECT / "backend" / "ui" / "observation.py"),
            default_timeout=20,
        ).run()
        self.assertFalse(app.exception)
        selector = next(radio for radio in app.radio if radio.label == "Ansicht")
        selector.set_value("Modelle & Limits").run()
        self.assertFalse(app.exception)
        self.assertGreaterEqual(len(app.dataframe), 1)


if __name__ == "__main__":
    unittest.main()
