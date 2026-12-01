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
    def test_phase_load_preview_is_offline_and_does_not_edit_live_settings(self):
        import json
        import re
        from backend.ui.phase_load_dashboard import component_html
        from backend.llms.inference import definition
        from backend.llm_usage_comparison.simulator import available_models
        from backend.ui import comparison_details as details

        models = available_models(include_archived=True)
        local = next(m for m in models if m["provider"] == "local" and m["key"] == "qwen3")
        path, _ = definition("local", local["model"])
        before = hashlib.sha256(path.read_bytes()).hexdigest()
        html = component_html()
        self.assertNotIn("/*__PLOTLY_JS__*/", html)
        self.assertNotIn("/*__DATA__*/", html)
        self.assertIn("Plotly.react", html)
        self.assertIn("PCA-Einbettung", html)
        self.assertIn("Parallelkoordinaten", html)
        self.assertNotIn('<aside class="ctrl"', html)
        self.assertIn('"controls"', html)
        data = json.loads(re.search(r'<script id="dash-data" type="application/json">(.*?)</script>', html, re.S).group(1))
        self.assertEqual(len(data["models"]), 8)
        self.assertEqual(set(data["defaults"]), {"phase1", "phase2", "phase3"})
        self.assertEqual(data["weights"]["accuracy"], .7)
        with patch.object(details, "save") as save:
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "ui/settings.py"), default_timeout=30).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.get("iframe")), 1)
            temperature = next(x for x in app.slider if x.label == "Temperatur (Änderung zu V3)")
            temperature.set_value(0.4).run()
            self.assertFalse(app.exception)
            updated = json.loads(re.search(r'<script id="dash-data" type="application/json">(.*?)</script>',
                                           app.get("iframe")[0].proto.srcdoc, re.S).group(1))
            self.assertEqual(updated["controls"]["phase3"]["temperature"], 0.4)
            self.assertEqual(updated["defaults"]["phase1"]["temperature"], 1.0)
            self.assertEqual(updated["defaults"]["phase2"]["temperature"], 0.7)
            next(b for b in app.button if b.label == "Zurücksetzen").click().run()
            self.assertFalse(app.exception)
            reset = json.loads(re.search(r'<script id="dash-data" type="application/json">(.*?)</script>',
                                         app.get("iframe")[0].proto.srcdoc, re.S).group(1))
            self.assertEqual(reset["controls"]["phase3"]["temperature"], 0.0)
            save.assert_not_called()
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), before)

    def test_parameter_range_chart_uses_log_view_only_for_wide_controls(self):
        from backend.llm_usage_comparison.parameter_view import (
            normalized, parameter_rows,
        )
        config = {"inference": {}, "runtime": {
            "default_temperature": 0, "default_max_tokens": 512,
            "max_output_tokens": 4096,
        }}
        rows = parameter_rows("local", "mlx-community/Qwen3-4B-Instruct-2507-4bit",
                              config, {"temperature": .6, "top_k": 40})
        temperature = next(row for row in rows if row["parameter"] == "temperature")
        topk = next(row for row in rows if row["parameter"] == "top_k")
        self.assertAlmostEqual(temperature["preview_pct"], 30.)
        self.assertGreater(topk["preview_pct"], 40.)
        self.assertNotEqual(topk["preview_pct"], 4.0)
        self.assertTrue(topk["changed"])


if __name__ == "__main__":
    unittest.main()
