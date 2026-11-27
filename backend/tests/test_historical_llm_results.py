"""Portable, offline checks for historical LLM dashboards and original CSVs."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.llm_usage_comparison.historical_evaluations import TESTS, load_runs
from backend.llm_usage_comparison.simulator import available_models
from backend.llm_usage_comparison.evidence import PHASES, display_cells, summarize, winners
from backend.ui.comparison_details import _diagram, _history_scatter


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

    def test_phase_chart_keeps_missing_phases_unmeasured(self):
        # A single recorded model does not create Phase 2/3 benchmark results.
        checks = [{"name": x, "passed": True, "seconds": .2} for x in
                  ("natural greeting without retrieval",
                   "mixed greeting and issue routing",
                   "conversation memory",
                   "customer order facts",
                   "policy retrieval and text generation",
                   "support dashboard classification",
                   "ticket persistence",
                   "customer question RAG classification")]
        report = {"models": [{"model": self.models[0]["model"], "checks": checks}]}
        summary = summarize(self.models, report)
        cells = display_cells(summary, PHASES, picked_winners=winners(summary))
        chart = _diagram(cells, self.models, PHASES)
        values = next(iter(chart.to_dict()["datasets"].values()))
        self.assertEqual(len(values), 8 * 3)
        self.assertEqual(
            {row["Dot status"] for row in values if row["Phase"] != "Phase 1"},
            {"Unmeasured"},
        )
        self.assertEqual(
            sum(row["Dot status"] == "Measured" for row in values), 1
        )

    def test_history_chart_is_true_scatter_with_original_sources(self):
        self._write_run()
        records, issues = load_runs(self.root, models=self.models)
        self.assertFalse(issues)
        spec = _history_scatter(records, self.models).to_dict()
        self.assertIn("facet", spec)
        self.assertEqual(spec["spec"]["mark"]["type"], "circle")
        self.assertEqual(spec["spec"]["encoding"]["x"]["field"], "accuracy_pct")


if __name__ == "__main__":
    unittest.main()
