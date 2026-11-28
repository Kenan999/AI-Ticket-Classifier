"""Portable, offline checks for historical LLM dashboards and original CSVs."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.llm_usage_comparison.historical_evaluations import TESTS, load_runs
from backend.llm_usage_comparison.simulator import available_models


class HistoricalLLMResultsTests(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.models = available_models(include_archived=True)
        self.assertEqual(len(self.models), 8)

    def _write_run(self, mode="smoke", prompt="V3", model=None, invalid=None):
        model = model or next(m for m in self.models if m["provider"] == "local")
        location = self.root / mode
        location.mkdir(parents=True, exist_ok=True)
        path = location / "local-run.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[
                "ticket_id", "expected", "predicted", "model_version",
                "prompt_version", "correct", "error",
            ])
            writer.writeheader()
            for index in range(TESTS[mode]):
                actual = "ORDER" if index % 2 == 0 else "INVOICE"
                predicted = actual if index % 4 else "CONTACT"
                correct = "True" if actual == predicted else "False"
                writer.writerow({
                    "ticket_id": str(index) if invalid != "duplicate" else "same",
                    "expected": actual,
                    "predicted": predicted,
                    "model_version": f"{model['provider']}:{model['model']}:batch-v1",
                    "prompt_version": prompt,
                    "correct": "True" if invalid == "false_accuracy" else correct,
                    "error": "",
                })
        return path

    def test_archived_comparison_is_separate_from_active_model_selection(self):
        from backend.llms.local_catalog import selection_options
        all_models = selection_options()
        selected = [entry for entry in all_models
                    if entry["id"] in ("gemini", "openai:gpt-4.1", "local:qwen3")]
        with patch("backend.llms.classification_selection.selected_options",
                   return_value=selected):
            self.assertEqual(len(available_models()), 3)
            self.assertEqual(len(available_models(include_archived=True)), 8)

    def test_valid_original_csv_is_summarized_without_model_substitution(self):
        self._write_run()
        rows, issues = load_runs(self.root, models=self.models)
        self.assertEqual(issues, [])
        self.assertEqual(len(rows), 1)
        record = rows[0]
        self.assertEqual(record["prompt"], "V3")
        self.assertEqual(record["mode"], "smoke")
        self.assertEqual(record["tickets"], 45)
        self.assertEqual(record["correct"], 33)
        self.assertAlmostEqual(record["accuracy_pct"], 100 * 33 / 45)
        self.assertGreaterEqual(record["macro_f1"], 0)
        self.assertLessEqual(record["macro_f1"], 1)

    def test_bad_or_incomplete_csv_never_becomes_measured_evidence(self):
        for invalid in ("duplicate", "false_accuracy"):
            with self.subTest(invalid=invalid):
                self._write_run(invalid=invalid)
                rows, issues = load_runs(self.root, models=self.models)
                self.assertEqual(rows, [])
                self.assertEqual(len(issues), 1)
        self._write_run()
        rows, issues = load_runs(self.root, models=self.models)
        self.assertEqual(len(rows), 1)
        self.assertEqual(issues, [])

    def test_phase_diagram_marks_missing_measurements_without_percentages(self):
        from backend.ui.comparison_details import _phase_diagram
        import math
        phases = ["Phase 1", "Phase 2", "Phase 3"]
        entries = []
        for model in self.models:
            for phase in phases:
                measured = phase == "Phase 1"
                entries.append({
                    "Model": model["label"], "Phase": phase,
                    "Pass rate": .75 if measured else None,
                    "Detail": "Recorded functional checks" if measured else "No data",
                    "Result": "6/8" if measured else "—",
                })
        spec = _phase_diagram(entries, self.models, phases).to_dict()
        self.assertIn("layer", spec)
        self.assertNotIn("hconcat", spec)
        self.assertNotIn("facet", spec)
        self.assertIn("Percent", str(spec))
        self.assertNotIn("wall_s", str(spec))
        self.assertNotIn("accuracy_pct", str(spec))
        datasets = [row for rows in spec["datasets"].values() for row in rows]
        self.assertEqual(len(datasets), 24)
        self.assertEqual(sum(item["Visible"] == "75%" for item in datasets), 8)
        self.assertEqual(sum(item["Visible"] == "—" for item in datasets), 16)
        self.assertTrue(all(item["Percent"] is None
                            for item in datasets if item["Phase"] != "Phase 1"))


if __name__ == "__main__":
    unittest.main()
