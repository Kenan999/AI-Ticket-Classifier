"""Two/three parallel tickets: real-test wiring with offline provider stubs."""
from contextlib import closing
from pathlib import Path
import json
import os
import sqlite3
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from backend.llm_usage_comparison import parallel_test
from backend.llm_usage_comparison.concurrency_benchmark import TICKETS
from backend.ui import observation as dashboard


class ParallelObservationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.observation_db = root / "observed.sqlite3"
        self.benchmark_db = root / "benchmark.sqlite3"
        env = patch.dict(os.environ, {
            "OBSERVATION_DB_PATH": str(self.observation_db),
            "EVALUATION_DB_PATH": str(root / "eval.sqlite3"),
        })
        env.start()
        self.addCleanup(env.stop)
        self.settings = {
            "database": {"type": "sqlite", "path": str(self.observation_db)},
            "recording": {"enabled": True, "sources": ["application", "chat", "evaluation"],
                          "sqlite_timeout_seconds": .1, "max_content_bytes": 65536},
            "pricing": {"gpt-4.1": {"input": 2.0, "cached_input": .5, "output": 8.0}},
        }
        self.sent = []
        self.lock = threading.Lock()
        self.peak = 0
        self.active = 0

    def fake_provider(self, provider, model, ticket, settings, *, timeout):
        with self.lock:
            self.active += 1
            self.peak = max(self.active, self.peak)
            self.sent.append(ticket)
        time.sleep(.035)
        with self.lock:
            self.active -= 1
        if ticket.endswith("failed"):
            raise HTTPError("https://example.invalid", 503, "Busy", {}, None)
        return {"valid": True, "observation_response": {
            "model": model, "usage": {"prompt_tokens": 100, "completion_tokens": 7}}}

    def rows(self):
        with closing(sqlite3.connect(self.observation_db)) as db:
            db.row_factory = sqlite3.Row
            return [dict(x) for x in db.execute("SELECT * FROM observations ORDER BY created_at")]

    def test_two_and_three_really_parallel_grouped_and_not_loop(self):
        for n in (2, 3):
            with self.subTest(parallel=n):
                tickets = TICKETS[:n]
                result = parallel_test.run_live_parallel_test(
                    "openai", "gpt-4.1", tickets, settings={"temperature": 0.0},
                    transport=self.fake_provider, observation_config=self.settings,
                    benchmark_path=self.benchmark_db)
                self.assertEqual(result["concurrency"], n)
                self.assertEqual(result["succeeded"], n)
                self.assertEqual(self.peak, n)
                rows = [r for r in self.rows() if r["run_id"] == result["run_id"]]
                self.assertEqual(len(rows), n)
                self.assertEqual(dashboard.group_kind(rows), "parallel")
                icon = dashboard.loop_marker(rows)
                self.assertIn(f"parallel-{n}", icon)
                self.assertNotIn("loop-animated", icon)
                self.assertIsNone(dashboard.fallback_summary(rows))
                self.assertTrue(all(dashboard.stored_metrics(row)["input_tokens"] == 100
                                    for row in rows))
                self.assertTrue(all(dashboard.stored_metrics(row)["estimated_standard_cost_usd"] > 0
                                    for row in rows))
                self.assertTrue(all(json.loads(row["request_json"])["_observation"]["run_kind"] == "parallel"
                                    for row in rows))
        raw = self.observation_db.read_bytes().decode("latin1")
        for ticket in TICKETS:
            self.assertNotIn(ticket, raw)
        self.assertEqual(len(self.sent), 5)

    def test_one_failed_request_remains_failed_not_fallback(self):
        result = parallel_test.run_live_parallel_test(
            "openai", "gpt-4.1", (TICKETS[0], "synthetic failed"),
            transport=self.fake_provider, observation_config=self.settings,
            benchmark_path=self.benchmark_db)
        self.assertEqual((result["succeeded"], result["errors"]), (1, 1))
        rows = self.rows()
        self.assertEqual(len(rows), 2)
        self.assertEqual(dashboard._group_status(rows), "error")
        self.assertEqual(dashboard.group_kind(rows), "parallel")
        failed = next(row for row in rows if row["error_json"] is not None)
        self.assertEqual(json.loads(failed["error_json"])["code"], "http_503")
        self.assertEqual(dashboard.stored_metrics(failed)["http_status"], 503)
        self.assertFalse(any(json.loads(row["request_json"])["_observation"].get("fallback_used")
                             for row in rows))

    def test_disabled_observation_prevents_any_transport(self):
        config = {**self.settings, "recording": {"enabled": False, "sources": ["application"]}}
        with self.assertRaisesRegex(ValueError, "Observation recording"):
            parallel_test.run_live_parallel_test(
                "openai", "gpt-4.1", TICKETS[:2],
                transport=self.fake_provider, observation_config=config,
                benchmark_path=self.benchmark_db)
        self.assertEqual(self.sent, [])

    def test_ui_has_explicit_button_and_sidebar_count(self):
        from streamlit.testing.v1 import AppTest
        from backend.tests.fixtures import active_selection
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        active_selection(self, folder.name)
        page = AppTest.from_file(str(Path(__file__).resolve().parents[2] /
                                     "backend/ui/settings.py"), default_timeout=30).run()
        self.assertFalse(page.exception)
        self.assertTrue(any(x.label == "Paralleltest · 2 oder 3 Tickets"
                            for x in page.sidebar.expander))
        self.assertEqual(len(page.sidebar.expander), 1)
        self.assertTrue(any(x.label == "Modell für den echten Test"
                            for x in page.sidebar.selectbox))
        self.assertTrue(any(b.label == "2 oder 3 auswählen" and b.disabled
                            for b in page.button))
        # Changing a simulation slider alone must not dispatch requests.
        page.radio[0].set_value("2").run()
        self.assertFalse(page.exception)
        self.assertTrue(any(b.label == "2 Tickets gleichzeitig testen" and not b.disabled
                            for b in page.button))

    def test_best_saved_measurement_is_preserved_but_reset_restores_v3(self):
        from backend.ui.phase_load_dashboard import _saved_parallel_runs
        from streamlit.testing.v1 import AppTest
        from backend.tests.fixtures import active_selection

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        active_selection(self, root)
        bench = root / "benchmark.sqlite3"
        with closing(sqlite3.connect(bench)) as db:
            db.execute("""CREATE TABLE operational_load_runs (
                run_id TEXT, started_at TEXT, provider TEXT, model TEXT,
                concurrency INTEGER, requests INTEGER, succeeded INTEGER,
                errors INTEGER, wall_s REAL, details_json TEXT
            )""")
            db.executemany(
                "INSERT INTO operational_load_runs VALUES (?,?,?,?,?,?,?,?,?,?)",
                [
                    ("slow-two", "2026-12-01T01:00:00Z", "openai", "gpt-4.1",
                     2, 2, 2, 0, 5.0, "[]"),
                    ("fast-three", "2026-12-01T01:01:00Z", "gemini", "gemini-3.5-flash-lite",
                     3, 3, 3, 0, 1.13, "[]"),
                    ("failed-fast", "2026-12-01T01:02:00Z", "openai", "gpt-4.1",
                     3, 3, 2, 1, 0.01, "[]"),
                ])
            db.commit()
        with patch.dict(os.environ, {"LLM_CONCURRENCY_BENCHMARK_DB": str(bench)}):
            latest, best = _saved_parallel_runs()
            self.assertEqual(latest["run_id"], "failed-fast")
            self.assertEqual(best["run_id"], "fast-three")
            page = AppTest.from_file(
                str(Path(__file__).resolve().parents[2] / "backend/ui/settings.py"),
                default_timeout=30).run()
            self.assertFalse(page.exception)
            self.assertEqual(page.radio[0].value, 1)
            selected_before = page.sidebar.selectbox[0].value
            page.radio[0].set_value(2).run()
            next(b for b in page.sidebar.button if b.label == "Zurücksetzen").click().run()
            self.assertFalse(page.exception)
            # Best real-world load test remains stored, but must NEVER replace
            # the saved V3 reference settings when resetting the simulation.
            self.assertEqual(page.radio[0].value, 1)
            self.assertEqual(page.sidebar.selectbox[0].value, selected_before)
            self.assertTrue(page.sidebar.info)
            self.assertIn("Gespeicherte V3-Referenz geladen",
                          page.session_state["parallel-reset-notice"])
            _, after = _saved_parallel_runs()
            self.assertEqual(after["run_id"], "fast-three")



if __name__ == "__main__":
    unittest.main()
