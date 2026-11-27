"""Regression: Gemini 3.1 and 3.5 V1 smoke results must never swap in Evaluation UI."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.evaluation import evaluate, sweep
from backend.ui import evaluation as dashboard
from streamlit.testing.v1 import AppTest


class GeminiV1SmokeIsolationTests(unittest.TestCase):
    def test_model_pinning_even_with_wrong_environment_override(self):
        from backend.llms.registry import default_model
        self.assertEqual(evaluate.PROVIDERS["gemini-v1"]["model"], "gemini-3.5-flash-lite")
        self.assertEqual(evaluate.PROVIDERS["gemini-gemini31flashlite-v1"]["model"],
                         "gemini-3.1-flash-lite")
        seen = []
        def pretend_predict(text, provider="baseline", env=None):
            seen.append(env["GEMINI_MODEL"])
            return "INVOICE", .9, "gemini:" + env["GEMINI_MODEL"], ""
        ticket = [{"ticket_id":"synthetic", "text":"Synthetic test", "expected":"INVOICE"}]
        with patch.object(evaluate,"classify_ticket",side_effect=pretend_predict), \
             patch.object(evaluate,"category_to_label",return_value={"INVOICE":"INVOICE"}):
            evaluate._run_evaluation(ticket,"gemini-v1",environment={
                "GEMINI_MODEL":"gemini-3.1-flash-lite","EVALUATION_REQUEST_INTERVAL_SECONDS":"0"})
            evaluate._run_evaluation(ticket,"gemini-gemini31flashlite-v1",environment={
                "GEMINI_MODEL":"gemini-3.5-flash-lite","EVALUATION_REQUEST_INTERVAL_SECONDS":"0"})
        self.assertEqual(seen, ["gemini-3.5-flash-lite","gemini-3.1-flash-lite"])

    def test_v1_smoke_ui_switch_reads_separate_files_and_never_shows_wrong_score(self):
        # Archived Gemini 3.1/3.5 results remain testable without exposing
        # Gemini 3.1 in the active three-model project dashboard.
        from backend.llms.local_catalog import selection_options
        legacy_geminis = [item for item in selection_options()
                          if item["provider"] == "gemini"]
        with tempfile.TemporaryDirectory() as root:
            folder=Path(root)
            with patch("backend.llms.classification_selection.selected_options", return_value=legacy_geminis), \
                 patch.object(evaluate,"RESULTS_DIR",folder), \
                 patch.object(sweep,"database_path",return_value=folder/"sweeps.sqlite"):
                for method,model in (
                    ("gemini-v1","gemini-3.5-flash-lite"),
                    ("gemini-gemini31flashlite-v1","gemini-3.1-flash-lite")):
                    rows=[]
                    for i in range(45):
                        valid=model=="gemini-3.1-flash-lite"
                        correct=valid and i < 42
                        rows.append({
                            "ticket_id":str(i),
                            "text":"Synthetic test data",
                            "expected":"INVOICE",
                            "predicted":"INVOICE" if correct else "ACCOUNT" if valid else "[FEHLER]",
                            "confidence":.9 if valid else 0.,
                            "model_version":"gemini:"+model+":batch-v1",
                            "prompt_version":"V1",
                            "correct":correct,
                            "error":"" if valid else "gemini temporary error (HTTP 503); retries exhausted"
                        })
                    evaluate.save_results(rows,evaluate.results_path(method,"smoke",batch=True))
                app=AppTest.from_file(
                    str(evaluate.PROJECT_ROOT/"backend/ui/evaluation.py"),
                    default_timeout=35).run()
                self.assertFalse(app.exception)
                selector=lambda: next(x for x in app.selectbox if x.label=="3. Modell / Verfahren")
                next(x for x in app.selectbox if x.label=="2. Prompt-Version").select("V1").run()
                selector().set_value("gemini-3.1-flash-lite").run()
                self.assertFalse(app.exception)
                self.assertEqual(selector().value,"gemini-gemini31flashlite")
                score=[x.value for x in app.metric if x.label=="Accuracy"]
                self.assertEqual(score,["0.93"])
                selector().set_value("gemini-3.5-flash-lite").run()
                self.assertFalse(app.exception)
                self.assertEqual(selector().value,"gemini")
                self.assertFalse(any(x.label=="Accuracy" for x in app.metric))
                self.assertTrue(any(x.value=="Anfragefehler" for x in app.subheader))

    def test_mismatched_csv_rows_are_rejected(self):
        wrong={"model_version":"gemini:gemini-3.1-flash-lite:batch-v1",
               "prompt_version":"V1"}
        self.assertFalse(dashboard.compatible_results("gemini-v1",[wrong]))
        correct={"model_version":"gemini:gemini-3.5-flash-lite:batch-v1",
                 "prompt_version":"V1"}
        self.assertFalse(dashboard.compatible_results(
            "gemini-gemini31flashlite-v1",[correct]))


if __name__=="__main__":
    unittest.main()
