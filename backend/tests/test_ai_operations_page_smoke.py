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
from backend.tests.fixtures import active_selection, functional_evidence

PROJECT = Path(__file__).resolve().parents[2]
PAGES = ("evaluation", "observation", "settings")


class AIOperationsPageSmokeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        folder = Path(temporary.name)
        active_selection(self, folder)
        functional_evidence(self, folder)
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

    def test_llm_configuration_has_native_sidebar_and_eight_model_charts(self):
        import json
        import re
        from backend.llm_usage_comparison.simulator import available_models

        self.assertEqual(len(available_models()), 3)
        self.assertEqual(len(available_models(include_archived=True)), 8)
        app = AppTest.from_file(
            str(PROJECT / "backend" / "ui" / "settings.py"), default_timeout=30,
        ).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.get("iframe")), 1)
        self.assertTrue(any(title.value == "Steuerung" for title in app.sidebar.header))
        self.assertEqual({widget.label for widget in app.slider},
                         {"Temperatur", "Wiederholungen", "Angenommene Leistungsaufnahme (W)"})
        self.assertFalse(any(x.label == "Anzahl Tickets" for x in app.number_input))
        self.assertEqual(list(app.radio[0].options), ["1", "2", "3"])
        self.assertEqual(app.get("select_slider")[0].label, "Maximale Token")
        self.assertEqual(app.radio[0].label, "Gleichzeitige Anfragen")
        self.assertEqual(app.checkbox[0].value, True)
        self.assertEqual(len([b for b in app.button if b.label == "Zurücksetzen"]), 1)
        src = app.get("iframe")[0].proto.srcdoc
        self.assertIn("PCA-Einbettung", src)
        self.assertIn("Parallelkoordinaten", src)
        self.assertNotIn('<aside class="ctrl"', src)
        self.assertNotIn('id="themeSeg"', src)
        self.assertIn("hostTheme()", src)
        self.assertNotIn("Prompt V3 bleibt unverändert", src)
        match = re.search(r'<script id="dash-data" type="application/json">(.*?)</script>', src, re.S)
        self.assertIsNotNone(match)
        data = json.loads(match.group(1))
        self.assertEqual(len(data["models"]), 8)
        self.assertEqual(len({m["id"] for m in data["models"]}), 8)
        self.assertEqual(data["controls"]["phase3"],
                         {"temperature": 0.0, "max_tokens": 256, "retries": 2})
        self.assertEqual(data["controls"]["concurrency"], 1)

    def test_observation_filter_exposes_qwen3_before_any_traces_exist(self):
        """The active model selector must not depend on saved/archived requests."""
        from backend.llms.local_catalog import CATALOG
        app = AppTest.from_file(
            str(PROJECT / "backend" / "ui" / "observation.py"),
            default_timeout=20,
        ).run()
        self.assertFalse(app.exception)
        options = {button.key: button.label for button in app.button
                   if button.key and button.key.startswith("obs-model-option-")}
        self.assertEqual(len(options), 3)
        local = [label for label in options.values() if label.startswith("Local · ")]
        self.assertEqual(len(local), 1)
        self.assertIn("Qwen3", local[0])
        self.assertNotIn(CATALOG[1]["label"], local[0])

        # A saved browser session may refer to a previously enabled model.
        app.session_state["obs_model_filter"] = ("local", CATALOG[1]["model"])
        app.run()
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state["obs_model_filter"])
        options_again = {button.key: button.label for button in app.button
                         if button.key and button.key.startswith("obs-model-option-")}
        self.assertEqual(options_again, options)

        next(button for button in app.button if button.label == "Test").click().run()
        self.assertFalse(app.exception)
        model_dropdown = next(dropdown for dropdown in app.selectbox
                              if dropdown.label == "LLM")
        self.assertEqual(len(model_dropdown.options), 3)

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
