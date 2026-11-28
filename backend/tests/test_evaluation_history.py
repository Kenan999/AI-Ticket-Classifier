import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.evaluation import history
from backend.evaluation.evaluate import run_evaluation

class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.env = patch.dict(os.environ, {
            "EVALUATION_DB_PATH": str(Path(self.tmp.name)/"history.sqlite3"),
            "OBSERVATION_DB_PATH": str(Path(self.tmp.name)/"observation.sqlite3")})
        self.env.start()
        self.tickets = [{"ticket_id":"one","text":"Where is my invoice?","expected":"INVOICE"}]
    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def test_repeated_runs_are_retained(self):
        for _ in range(2):
            run_evaluation(self.tickets, provider="baseline", mode="smoke")
        records = history.runs()
        self.assertEqual(len(records), 2)
        self.assertNotEqual(records[0]["id"], records[1]["id"])
        self.assertTrue(all(r["saved_results"] == 1 for r in records))
        self.assertEqual(history.detail(records[0]["id"])["results"][0]["text"], self.tickets[0]["text"])

    def test_failed_run_keeps_finished_ticket(self):
        with patch("backend.evaluation.evaluate.classify_ticket", side_effect=[
            ("INVOICE", .9, "test", ""), RuntimeError("failure")]):
            with self.assertRaises(RuntimeError):
                run_evaluation(self.tickets * 2, provider="baseline")
        record = history.runs()[0]
        self.assertEqual(record["status"], "failed")
        self.assertEqual(record["saved_results"], 1)

    def test_snapshot_excludes_credentials_and_preserves_settings(self):
        config = history.snapshot({"provider":"local","prompt_version":"V2"},
            {"LOCAL_LLM_MODEL":"test", "LOCAL_LLM_TIMEOUT_SECONDS":"120", "OPENAI_API_KEY":"secret"}, False, self.tickets)
        self.assertNotIn("secret", history.encode(config))
        self.assertEqual(config["temperature_requested"], 0)
        self.assertEqual(config["environment_overrides"]["LOCAL_LLM_TIMEOUT_SECONDS"], "120")

    def test_legacy_import_is_idempotent_and_preserves_multiline_text(self):
        p = Path(self.tmp.name)/"old.csv"
        p.write_text('text,expected,predicted\n"hello\ninvoice",INVOICE,INVOICE\n')
        self.assertEqual(history.import_csvs(p.parent), 1)
        self.assertEqual(history.import_csvs(p.parent), 0)
        data = history.detail(history.runs()[0]["id"])
        self.assertEqual(data["results"][0]["text"], "hello\ninvoice")
        self.assertIn("Unknown", json.loads(data["run"]["config_json"])["configuration"])

    def test_transport_is_saved_before_run_completes(self):
        ident = history.start("baseline", {}, {}, False, self.tickets)
        token = history.active_run.set(ident)
        try:
            history.transport_start("request", "local", "model", {"temperature":0}, history.now())
            history.transport_finish("request", {"answer":"INVOICE"}, None, history.now())
        finally:
            history.active_run.reset(token)
        data = history.detail(ident)
        self.assertEqual(data["run"]["status"], "running")
        self.assertEqual(json.loads(data["requests"][0]["request_json"])["temperature"], 0)
        self.assertEqual(json.loads(data["requests"][0]["response_json"])["answer"], "INVOICE")

    def test_other_observations_do_not_create_history(self):
        history.transport_start("other","local","model",{},history.now())
        self.assertFalse(history.path().exists())

    def test_history_view_renders_saved_run(self):
        from streamlit.testing.v1 import AppTest
        run_evaluation(self.tickets, provider="baseline", mode="smoke")
        app = AppTest.from_string("from backend.evaluation.history_view import render\nrender()").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.selectbox), 1)

if __name__ == "__main__":
    unittest.main()
