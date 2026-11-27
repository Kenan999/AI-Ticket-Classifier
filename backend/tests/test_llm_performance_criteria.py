"""The configuration criteria must never turn absent timing into an estimate."""
import hashlib
import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from backend.llm_usage_comparison.performance import performance_rows


class PerformanceCriteriaTests(unittest.TestCase):
    def setUp(self):
        self.models = [
            {"provider": "openai", "label": "Cloud A", "model": "cloud-a"},
            {"provider": "local", "label": "Local B", "model": "local-b"},
            {"provider": "gemini", "label": "Cloud C", "model": "cloud-c"},
        ]
        self.records = [
            {"model": "cloud-a", "mode": "final", "prompt": "V3",
             "accuracy_pct": 92.0, "macro_f1": .9, "correct": 92, "tickets": 100},
            {"model": "local-b", "mode": "final", "prompt": "V3",
             "accuracy_pct": 95.0, "macro_f1": .94, "correct": 95, "tickets": 100},
        ]
        self.suites = [
            {"model": "cloud-a", "status": "Measured",
             "seconds": 15.0, "count": 8, "total": 8, "passed": 8},
            {"model": "local-b", "status": "Incomplete",
             "seconds": None, "count": 7, "total": 8, "passed": None},
        ]

    def test_filters_separately_and_never_fabricates_speed(self):
        rows = performance_rows(self.models, self.records, self.suites,
                                min_accuracy=90, max_suite_seconds=20)
        by_id = {row["Model ID"]: row for row in rows}
        self.assertEqual(by_id["cloud-a"]["Criteria"], "Meets both criteria")
        self.assertEqual(by_id["cloud-a"]["8-check suite (s)"], 15.0)
        self.assertEqual(by_id["local-b"]["Criteria"], "Timing not measured")
        self.assertIsNone(by_id["local-b"]["8-check suite (s)"])
        self.assertEqual(by_id["cloud-c"]["Criteria"], "No dataset measurement")

    def test_slider_thresholds_change_status_not_observations(self):
        rows = performance_rows(self.models, self.records, self.suites,
                                min_accuracy=93, max_suite_seconds=10)
        by_id = {row["Model ID"]: row for row in rows}
        self.assertEqual(by_id["cloud-a"]["Criteria"], "Below accuracy threshold")
        self.assertEqual(by_id["local-b"]["Criteria"], "Timing not measured")
        self.assertEqual(self.records[0]["accuracy_pct"], 92.0)
        self.assertEqual(self.suites[0]["seconds"], 15.0)

    def test_invalid_choices_rejected(self):
        with self.assertRaises(ValueError):
            performance_rows(self.models, [], [], mode="demo")
        with self.assertRaises(ValueError):
            performance_rows(self.models, [], [], prompt="V4")
        with self.assertRaises(ValueError):
            performance_rows(self.models, [], [], min_accuracy=120)


class PerformanceControlsUITests(unittest.TestCase):
    def test_one_chart_criteria_sliders_cloud_and_local_controls(self):
        import backend.ui.comparison_details as details
        from backend.llms.inference import definition
        from backend.llm_usage_comparison.simulator import available_models

        models = available_models(include_archived=True)
        local = next(m for m in models if m["provider"] == "local"
                     and m["key"] == "qwen3")
        sample = [{
            "model": local["model"], "label": local["label"],
            "provider": "local", "mode": "final", "prompt": "V3",
            "tickets": 1800, "correct": 1700, "errors": 0,
            "accuracy_pct": 1700 / 1800 * 100,
            "macro_f1": .92, "source": "synthetic-test-only.csv",
        }]
        config_path, _ = definition("local", local["model"])
        before = hashlib.sha256(config_path.read_bytes()).hexdigest()
        page = str((Path(__file__).resolve().parents[1] /
                    "ui/llm_usage_comparison.py"))
        with patch.object(details, "load_runs", return_value=(sample, [])),              patch.object(details, "save") as save:
            app = AppTest.from_file(page, default_timeout=25).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.get("vega_lite_chart")), 1)
            self.assertTrue(any(m.label == "At or above accuracy target"
                                for m in app.metric))
            self.assertEqual(len(app.selectbox[-1].options), 8)
            self.assertTrue(any(s.label == "Minimum accuracy (%)"
                                for s in app.slider))
            self.assertTrue(any(s.label == "Max recorded suite time (s)"
                                for s in app.slider))
            self.assertFalse(any("All recorded evaluation results" in e.label
                                 for e in app.expander))

            # Moving a slider does not save a configuration or change evidence.
            next(s for s in app.slider
                 if s.label == "Minimum accuracy (%)").set_value(96).run()
            self.assertFalse(app.exception)
            save.assert_not_called()

            # Draft one supported local setting, commit only on explicit Save.
            next(x for x in app.checkbox
                 if x.label == "Override temperature").check()
            next(x for x in app.slider
                 if x.label == "temperature").set_value(.4)
            next(x for x in app.button
                 if x.label == "Save selected model overrides").click().run()
            self.assertFalse(app.exception)
            save.assert_called_once_with("local", local["model"],
                                         {"temperature": .4})

            # The cloud model exposes provider-specific controls, not local
            # sampling controls such as top-k or min-p.
            model_selector = next(x for x in app.selectbox
                                  if x.label == "LLM to configure")
            cloud_idx = next(i for i, m in enumerate(models)
                             if m["model"] == "gpt-4.1")
            model_selector.select(cloud_idx).run()
            self.assertFalse(app.exception)
            controls = {x.label for x in app.slider} - {
                "Minimum accuracy (%)", "Max recorded suite time (s)",
            }
            self.assertEqual(controls, {
                "temperature", "max_output_tokens", "top_p",
                "presence_penalty", "frequency_penalty",
            })
        self.assertEqual(
            hashlib.sha256(config_path.read_bytes()).hexdigest(), before,
            "Rendering and previews must not edit real model configuration",
        )


if __name__ == "__main__":
    unittest.main()
