"""Regression tests: existing PCA/parcoords and recorded V3/HTTP sources.

No LLM requests, mutation of result databases, or live model control.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import re
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from backend.llm_usage_comparison.concurrency_benchmark import fingerprint
from backend.llm_usage_comparison.phase_projection import load_baselines
from backend.llm_usage_comparison.reference_evidence import (
    V3_EXPORTS, verified_v3_models, saved_http_runs,
)
from backend.ui.phase_load_dashboard import component_html


class ReferenceEvidenceTests(unittest.TestCase):
    def test_all_eight_v3_accuracy_counts_are_real_and_match_snapshot(self):
        baseline = load_baselines()
        evidence = verified_v3_models(baseline["models"])
        self.assertEqual(evidence["total_count"], 8)
        self.assertEqual(evidence["verified_count"], 8)
        self.assertEqual(evidence["snapshot_disagreements"], 0)
        self.assertEqual(len(V3_EXPORTS), 8)
        models = {m["id"]: m for m in evidence["models"]}
        for model in models.values():
            self.assertEqual(model["total"], 1800)
            self.assertEqual(model["evaluation_source"], "csv_v3_verified")
            self.assertAlmostEqual(model["acc3"], model["correct"] / model["total"])
        self.assertEqual(models["gemini-3.5-flash-lite"]["correct"], 1800)
        self.assertEqual(models["gpt-4.1"]["correct"], 1718)
        self.assertEqual(models["qwen3"]["correct"], 1698)

    def test_original_csv_takes_precedence_over_stale_snapshot(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / V3_EXPORTS["gpt-4.1"]
            path.parent.mkdir(parents=True)
            with path.open("w", newline="", encoding="utf-8") as handle:
                w = csv.DictWriter(handle, fieldnames=[
                    "expected", "predicted", "correct", "prompt_version", "model_version",
                ])
                w.writeheader()
                w.writerows([
                    {"expected": "ORDER", "predicted": "ORDER", "correct": "True",
                     "prompt_version": "V3", "model_version": "openai:gpt-4.1:batch-v1"},
                    {"expected": "ORDER", "predicted": "DELIVERY", "correct": "False",
                     "prompt_version": "V3", "model_version": "openai:gpt-4.1:batch-v1"},
                ])
            old = {"id": "gpt-4.1", "label": "gpt-4.1", "total": 2,
                   "correct": 2, "acc3": 1.0}
            summary = verified_v3_models([old], root=root)
            self.assertEqual(summary["verified_count"], 1)
            self.assertEqual(summary["snapshot_disagreements"], 1)
            self.assertEqual(summary["models"][0]["correct"], 1)
            self.assertEqual(summary["models"][0]["acc3"], .5)
            self.assertEqual(old["correct"], 2)  # The stored snapshot was not altered.

    def test_missing_or_invalid_csv_does_not_create_false_measurements(self):
        with tempfile.TemporaryDirectory() as folder:
            model = {"id": "qwen3", "label": "Qwen3", "correct": 9,
                     "total": 10, "acc3": .9}
            result = verified_v3_models([model], root=Path(folder))
            self.assertEqual(result["verified_count"], 0)
            self.assertEqual(result["models"][0]["evaluation_source"], "snapshot")

    def test_http_records_require_matching_current_settings_and_valid_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "parallel.sqlite3"
            with sqlite3.connect(p) as db:
                db.execute("""CREATE TABLE operational_load_runs (
                    started_at TEXT,provider TEXT,model TEXT,fingerprint TEXT,
                    settings_json TEXT,concurrency INTEGER,requests INTEGER,
                    succeeded INTEGER,errors INTEGER,wall_s REAL,mean_latency_s REAL)""")
                db.execute("INSERT INTO operational_load_runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                           ("2026-12-01", "gemini", "gemini-3.5-flash-lite",
                            fingerprint({}), "{}", 2, 2, 2, 0, 1.0523, 1.02732))
                db.execute("INSERT INTO operational_load_runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                           ("2026-12-02", "gemini", "gemini-3.5-flash-lite",
                            fingerprint({"temperature": .5}), '{"temperature":.5}',
                            2, 2, 2, 0, .2, .2))
                db.execute("INSERT INTO operational_load_runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                           ("2026-12-03", "gemini", "gemini-3.5-flash-lite",
                            fingerprint({}), "{}", 3, 3, 4, 0, 1.1, .4))
            with patch("backend.llm_usage_comparison.reference_evidence.definition",
                       return_value=(Path("fake"), {"inference": {}})):
                rows = saved_http_runs(path=p)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["requests"], 2)
            self.assertEqual(rows[0]["succeeded"], 2)
            self.assertEqual(rows[0]["wall_s"], 1.0523)
            self.assertNotIn("accuracy", rows[0])

    def test_archive_merges_without_overwriting_newer_main_measurements(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            db_file, archive = root / "primary.sqlite3", root / "archived.json"
            columns = ("started_at", "provider", "model", "fingerprint", "settings_json",
                       "concurrency", "requests", "succeeded", "errors", "wall_s",
                       "mean_latency_s")
            with sqlite3.connect(db_file) as db:
                db.execute("CREATE TABLE operational_load_runs (" + ",".join(
                    f"{c} " + ("INTEGER" if c in ("concurrency", "requests", "succeeded", "errors")
                               else "REAL" if c in ("wall_s", "mean_latency_s") else "TEXT")
                    for c in columns) + ")")
                db.execute("INSERT INTO operational_load_runs VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                           ("2026-12-01T03:13:00+00:00", "gemini", "gemini-3.5-flash-lite",
                            fingerprint({}), "{}", 2, 2, 2, 0, 1.0523, 1.02732))
            rows = [dict(zip(columns, row)) for row in [
                ("2026-11-27T09:35:00+00:00", "gemini", "gemini-3.5-flash-lite",
                 fingerprint({}), "{}", 1, 1, 1, 0, .591, .590),
                ("2026-11-27T09:35:00+00:00", "gemini", "gemini-3.5-flash-lite",
                 fingerprint({}), "{}", 2, 2, 2, 0, .59564, .56376),
            ]]
            archive.write_text(json.dumps({"format_version": 1, "records": rows}), encoding="utf-8")
            with patch("backend.llm_usage_comparison.reference_evidence.definition",
                       return_value=(Path("fake"), {"inference": {}})):
                runs = saved_http_runs(path=db_file, archive_path=archive)
            self.assertEqual(len(runs), 2)
            self.assertEqual({r["concurrency"]: r["wall_s"] for r in runs},
                             {1: .591, 2: 1.0523})
            self.assertEqual(runs[0]["concurrency"], 2)

    def test_current_archived_qwen_failure_is_not_v3_classification_accuracy(self):
        # If the local archived baseline is present, its active settings and
        # HTTP error count must be kept separate from classification accuracy.
        from backend.llm_usage_comparison.reference_evidence import ARCHIVED_HTTP
        if not ARCHIVED_HTTP.is_file():
            self.skipTest("Local archived operational dataset not installed")
        runs = saved_http_runs()
        qwen = [r for r in runs if r["model_id"] == "qwen3" and r["concurrency"] == 3]
        self.assertEqual(len(qwen), 1)
        self.assertEqual(qwen[0]["requests"], 3)
        self.assertEqual(qwen[0]["succeeded"], 2)
        self.assertEqual(qwen[0]["errors"], 1)
        self.assertAlmostEqual(qwen[0]["wall_s"], 5.42581)
        self.assertNotIn("accuracy", qwen[0])

    def test_only_two_existing_charts_with_evidence_in_same_plots(self):
        with patch("backend.ui.phase_load_dashboard.saved_http_runs", return_value=[{
            "model_id": "gemini-3.5-flash-lite", "concurrency": 2,
            "requests": 2, "succeeded": 2, "errors": 0,
            "wall_s": 1.0523, "mean_latency_s": 1.02732,
            "temperature": 0.0, "max_tokens": 256,
        }]):
            html = component_html("light")
        m = re.search(r'<script id="dash-data" type="application/json">(.*?)</script>',
                      html, re.S)
        self.assertIsNotNone(m)
        obj = json.loads(m.group(1))
        self.assertEqual(obj["evaluation_evidence"]["verified"], 8)
        self.assertEqual(len(obj["models"]), 8)
        self.assertEqual(len(obj["http_measurements"]), 1)
        self.assertNotIn("qwen_keep", obj["controls"])
        self.assertNotIn("phase3_qwen_keep", html)
        self.assertNotIn("st.qwen", html)
        self.assertIn("T3+(c.temperature-DEF.phase3.temperature)", html)
        self.assertIn("m.location==='local' ? st.watts*t1/3600 : null", html)
        self.assertAlmostEqual(obj["models"][2]["acc3"], 1.0)
        self.assertEqual(html.count('type="radio" name="chart"'), 2)
        self.assertNotIn('id="emb-reference"', html)
        self.assertNotIn('id="pc-reference"', html)
        self.assertNotIn('value="measured"', html)
        self.assertNotIn('id="pane-measured"', html)
        self.assertIn('function referenceMatched(m, k, p)', html)
        self.assertIn('function evidenceTooltip(r,k,p)', html)
        self.assertIn('const exactMeasured=!!(isP3', html)
        self.assertIn('const time=chosen ? chosen.wall_s*factor', html)
        self.assertIn('http_wall_measured', html)
        self.assertIn('http_anchored_projection', html)
        self.assertIn('const operationalFailure=exactMeasured', html)
        self.assertIn('Gesamtdauer ${st.conc} Anfr. · s (log)', html)
        # Avoid presenting a relative weighted ranking such as 0.80 as the
        # 95.44% classification result of GPT-4.1. Baseline and scenario
        # result must be on the same percentage scale in the *existing* plot.
        self.assertIn("{label:'Echte V3-Genauigkeit %'", html)
        self.assertIn("{label:'Simulationsergebnis %'", html)
        self.assertIn('acc:100*r.m.acc3,lt:', html)
        self.assertIn('s:100*r.ph[k].accuracy', html)
        self.assertNotIn("{label:'Bewertung (Szenario)'", html)


if __name__ == "__main__":
    unittest.main()
