"""Keep large historical final-import lookup indexed and source-verified."""
import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.evaluation.evaluate import PROVIDERS
from backend.evaluation import result_sources


class EvaluationImportQueryPerformanceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.database = self.root / "imports.sqlite3"
        self.output = self.root / "results" / "evaluation" / "verified-final.csv"
        self.output.parent.mkdir(parents=True)
        self.output.write_bytes(b"expected,predicted,correct\nACCOUNT,ACCOUNT,True\n")
        self.model = PROVIDERS["gemini-v3"]["model"]
        with sqlite3.connect(self.database) as db:
            db.execute("""CREATE TABLE evaluation_runs (
                legacy_key TEXT UNIQUE, status TEXT, mode TEXT, method TEXT,
                model TEXT, prompt_version TEXT, config_json TEXT,
                started_at TEXT)""")
            original = {
                "origin": "verified deployed-server final CSV",
                "source_file": str(self.output.relative_to(self.root)),
                "source_sha256": hashlib.sha256(self.output.read_bytes()).hexdigest(),
            }
            records = [
                ("server-import-final:gemini-3.5-flash-lite:verified", "completed", "final", "gemini-v3", self.model, "V3", json.dumps(original), "2026-12-03"),
                ("server-import-final:gemini-3.1-flash-lite:wrong", "completed", "final", "gemini-v3", self.model, "V3", json.dumps(original), "2026-12-04"),
                ("server-import-final:gemini-3.5-flash-lite:incomplete", "running", "final", "gemini-v3", self.model, "V3", json.dumps(original), "2026-12-05"),
                ("server-import-final:gemini-3.5-flash-lite:wrong-mode", "completed", "smoke", "gemini-v3", self.model, "V3", json.dumps(original), "2026-12-06"),
            ]
            db.executemany("INSERT INTO evaluation_runs VALUES (?,?,?,?,?,?,?,?)", records)

    def test_prefix_lookup_uses_the_existing_legacy_key_index(self):
        # No fragile wall-clock threshold: assert the query planner uses a
        # prefix index range rather than scanning every historical run.
        with sqlite3.connect(self.database) as db:
            plan = " ".join(row[3] for row in db.execute(
                "EXPLAIN QUERY PLAN " + result_sources.SERVER_FINAL_IMPORT_QUERY))
        self.assertIn("SEARCH evaluation_runs USING INDEX", plan)
        self.assertIn("legacy_key>? AND legacy_key<?", plan)
        self.assertNotIn("SCAN evaluation_runs", plan)

    def test_only_verified_matching_final_import_is_loaded(self):
        with patch("backend.evaluation.history.path", return_value=self.database), \
             patch.object(result_sources, "ROOT", self.root), \
             patch.object(result_sources, "results_path", return_value=self.output):
            found = result_sources.with_verified_server_imports({})
            protected = result_sources.with_verified_server_imports({
                ("gemini-v3", "final"): {"status": "completed", "path": self.output,
                                         "source": "current successful sweep"},
            })
        self.assertEqual(set(found), {("gemini-v3", "final")})
        self.assertEqual(found[("gemini-v3", "final")]["source"], "verified server final import")
        self.assertEqual(found[("gemini-v3", "final")]["path"], self.output)
        self.assertEqual(protected[("gemini-v3", "final")]["source"], "current successful sweep")


if __name__ == "__main__":
    unittest.main()
