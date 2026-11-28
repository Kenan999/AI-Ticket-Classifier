"""Offline parity checks: no provider calls or writes to user databases."""
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.evaluation import dashboard, evaluate, local_batch
from backend.llms.local_catalog import CATALOG
from backend.tests.fixtures import temporary_active_selection
from backend.observation.tracing import _run
from backend.core.categories import PredictionResult


TICKETS = [
    {"ticket_id": "isolated-invoice", "text": "Please send my invoice", "expected": "INVOICE"},
    {"ticket_id": "isolated-account", "text": "I cannot sign in", "expected": "ACCOUNT"},
]


class EvaluationModelParityTests(unittest.TestCase):
    def setUp(self):
        temporary_active_selection(self)

    def test_all_models_and_prompt_versions_have_explicit_methods(self):
        with patch("backend.llms.local_catalog.installed", return_value=True):
            models = dashboard.evaluation_models({})
            versions = dashboard.configured_versions()
        self.assertEqual(len(models), 3)
        self.assertEqual(len(versions), 9)
        self.assertEqual(len({v["key"] for v in versions}), 9)
        for version in versions:
            self.assertIn(version["provider"], evaluate.PROVIDERS)
        self.assertTrue(all(len([v for v in versions if v["key"].endswith(prompt)]) == 3
                            for prompt in ("v1", "v2", "v3")))

    def test_local_result_paths_isolate_every_model_mode_prompt_and_batch(self):
        paths = set()
        for item in CATALOG:
            for prompt in ("v1", "v2", "v3"):
                for mode in evaluate.MODES:
                    for batch in (False, True):
                        method = f"local-{item['id']}-{prompt}"
                        path = evaluate.results_path(method, mode, batch=batch)
                        self.assertNotIn(path, paths)
                        paths.add(path)
                        self.assertEqual(path, evaluate.results_path("local-" + prompt, mode,
                                                                     batch=batch, model=item["model"]))
        self.assertEqual(len(paths), 72)

    def test_explicit_model_mismatch_or_unknown_model_cannot_mislabel_results(self):
        with self.assertRaises(ValueError):
            evaluate.results_path("local-gemma3-v1", "smoke", model=CATALOG[2]["model"])
        with self.assertRaises(ValueError):
            evaluate.results_path("local-v1", "smoke", model="unknown/model")

    def test_run_freezes_environment_and_forwards_endpoint(self):
        env = {"LOCAL_LLM_MODEL": CATALOG[1]["model"], "LOCAL_LLM_TIMEOUT_SECONDS": "42",
               "LOCAL_LLM_ENDPOINT": "http://127.0.0.1:18642/v1/chat/completions",
               "EVALUATION_REQUEST_INTERVAL_SECONDS": "0"}
        observed = []
        def reply(text, **kwargs):
            observed.append(kwargs)
            env["LOCAL_LLM_MODEL"] = CATALOG[2]["model"]
            return PredictionResult("INVOICE", .9, "local:" + kwargs["model"])
        with patch("backend.llms.local.classify_with_local", side_effect=reply):
            rows = evaluate.run_evaluation(TICKETS, "local-v2", environment=env)
        self.assertEqual([call["model"] for call in observed], [CATALOG[1]["model"]] * 2)
        self.assertEqual([call["prompt_version"] for call in observed], ["V2"] * 2)
        self.assertEqual(observed[0]["timeout"], 42)
        self.assertEqual(observed[0]["endpoint"], env["LOCAL_LLM_ENDPOINT"])
        self.assertTrue(all(row["prompt_version"] == "V2" for row in rows))

    def test_all_evaluation_methods_support_single_and_batch(self):
        versions = dashboard.configured_versions()
        env = {"LOCAL_LLM_MODEL": CATALOG[0]["model"], "EVALUATION_REQUEST_INTERVAL_SECONDS": "0"}
        for version in versions:
            method = version["provider"]
            info = evaluate.PROVIDERS[method]
            answers = [("INVOICE", .9, info["provider"] + ":" + version["model"], ""),
                       ("ACCOUNT", .9, info["provider"] + ":" + version["model"], "")]
            with self.subTest(method=method), patch.object(evaluate, "classify_ticket", side_effect=answers):
                rows = evaluate.run_evaluation(TICKETS, method, environment=env)
                self.assertTrue(all(row["correct"] for row in rows))
            batch_module = "backend.evaluation.local_batch.run" if info["provider"] == "local" else "backend.evaluation.batching.run"
            with self.subTest(method=method, batch=True), patch(batch_module, return_value=answers) as run:
                rows = evaluate.run_evaluation(TICKETS, method, batch=True, environment=env)
                self.assertTrue(all(row["correct"] for row in rows))
                if info["provider"] == "local":
                    self.assertEqual(run.call_args.args[2]["LOCAL_LLM_MODEL"], version["model"])
                self.assertEqual(run.call_args.args[1]["prompt_version"], info["prompt_version"])

    def test_local_configuration_is_loaded_from_environment(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
            "LOCAL_LLM_MODEL": CATALOG[3]["model"],
            "LOCAL_LLM_TIMEOUT_SECONDS": "90",
            "LOCAL_LLM_ENDPOINT": "http://127.0.0.1:1234/v1/chat/completions",
        }, clear=True):
            env = evaluate.load_env(Path(root) / "absent.env")
        self.assertEqual(env["LOCAL_LLM_MODEL"], CATALOG[3]["model"])
        self.assertEqual(env["LOCAL_LLM_TIMEOUT_SECONDS"], "90")
        self.assertIn(":1234/", env["LOCAL_LLM_ENDPOINT"])

    def test_failure_keeps_actual_model_identity(self):
        from backend.llms.retry import LLMError
        with patch("backend.llms.local.classify_with_local", side_effect=LLMError("offline")):
            result = evaluate.classify_ticket("invoice", "local-phi4mini-v3", env={})
        self.assertEqual(result[2], "local:" + CATALOG[2]["model"])
        self.assertTrue(result[3])

    def test_dashboard_rejects_wrong_prompt_and_wrong_model_rows(self):
        row = {"prompt_version": "V2", "model_version": "local:" + CATALOG[1]["model"]}
        self.assertTrue(dashboard.compatible_results("local-gemma3-v2", [row]))
        self.assertFalse(dashboard.compatible_results("local-gemma3-v1", [row]))
        self.assertFalse(dashboard.compatible_results("local-phi4mini-v2", [row]))

    def test_matrix_default_keeps_same_local_model(self):
        keys = ["local-gemma3-v1", "local-gemma3-v2", "local-phi4mini-v1"]
        self.assertEqual(dashboard.default_matrix_pair(keys), ("local-gemma3-v1", "local-gemma3-v2"))

    def test_display_uses_recorded_cloud_model_and_explicit_local_model(self):
        old = [{"model_version": "gemini:historically-measured-model:batch-v1"}]
        self.assertEqual(dashboard.model_label("gemini-v1", old), "historically-measured-model · V1")
        self.assertEqual(dashboard.model_label("local-gemma3-v3"), CATALOG[1]["model"] + " · V3")

    def test_batch_metadata_and_split_retries_keep_single_run(self):
        states, requests = [], []
        active = {"id": "isolated-run", "metadata": {"method": "local-gemma3-v2", "mode": "smoke"},
                  "recorded": False}
        def respond(request, **kwargs):
            body = json.loads(request.data)
            items = json.loads(body["messages"][1]["content"])["tickets"]
            requests.append(body)
            rows = [] if len(items) == 2 else [
                {"id": items[0]["id"], "category": "INVOICE", "confidence": .9}]
            return io.BytesIO(json.dumps({
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"results": rows})}}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            }).encode())
        token = _run.set(active)
        try:
            with patch.object(local_batch, "urlopen", side_effect=respond), \
                 patch.object(local_batch, "_configuration", return_value={"recording": {}}), \
                 patch.object(local_batch.store, "start") as start, \
                 patch.object(local_batch.store, "finish") as finish:
                rows = local_batch.run(TICKETS, evaluate.PROVIDERS["local-gemma3-v2"],
                    {"LOCAL_LLM_MODEL": CATALOG[1]["model"]}, lambda _: None, progress=states.append)
        finally:
            _run.reset(token)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(not row[3] for row in rows))
        self.assertEqual(states[-1]["requests"], 3)
        self.assertEqual(states[-1]["retries"], 2)
        self.assertEqual({call.kwargs["run_id"] for call in start.call_args_list}, {"isolated-run"})
        first = start.call_args_list[0].kwargs["request"]["_observation"]
        self.assertEqual(first["prompt_version"], "V2")
        self.assertEqual(first["mode"], "smoke")
        self.assertEqual(first["ticket_ids"], [ticket["ticket_id"] for ticket in TICKETS])
        self.assertTrue(active["recorded"])
        self.assertEqual(finish.call_count, 3)


class LocalBatchProgressDiagnosticsTests(unittest.TestCase):
    def test_recursive_progress_counts_terminal_tickets_and_preserves_failed_usage(self):
        states, during_request = [], []
        def respond(request, **kwargs):
            during_request.append(dict(states[-1]))
            body = json.loads(request.data)
            items = json.loads(body["messages"][1]["content"])["tickets"]
            if len(items) > 1:
                finish_reason, output = "length", {"results": []}
            elif items[0]["id"] == "0":
                finish_reason, output = "stop", {"results": [{"id": "0", "category": "INVOICE", "confidence": .9}]}
            else:
                finish_reason, output = "stop", {"results": []}
            return io.BytesIO(json.dumps({"choices": [{"finish_reason": finish_reason,
                "message": {"content": json.dumps(output)}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 22, "total_tokens": 33}}).encode())
        with patch.object(local_batch, "urlopen", side_effect=respond), \
             patch.object(local_batch, "_configuration", return_value={"recording": {}}), \
             patch.object(local_batch.store, "start"), \
             patch.object(local_batch.store, "finish") as finish:
            rows = local_batch.run(TICKETS, evaluate.PROVIDERS["local-gemma3-v1"],
                {"LOCAL_LLM_MODEL": CATALOG[1]["model"]}, lambda _: None, progress=states.append)
        self.assertEqual([state["completed"] for state in during_request], [0, 0, 1])
        self.assertEqual([state["requests"] for state in during_request], [1, 2, 3])
        self.assertEqual([state["completed"] for state in states], sorted(state["completed"] for state in states))
        self.assertTrue(all(0 <= state["completed"] <= 2 for state in states))
        self.assertEqual((states[-1]["completed"], states[-1]["errors"], states[-1]["retries"]), (2, 1, 2))
        self.assertEqual(sum(bool(row[3]) for row in rows), 1)
        first_response, first_error = finish.call_args_list[0].args[2:4]
        self.assertEqual(first_response["choices"][0]["finish_reason"], "length")
        self.assertEqual(first_response["usage"]["total_tokens"], 33)
        self.assertEqual(first_error["message"], "Incomplete local batch generation")
        self.assertEqual(finish.call_args_list[-1].args[3]["message"], "Incomplete batch response")

    def test_successful_subgroups_advance_progress_once(self):
        states, counts = [], []
        tickets = [dict(TICKETS[index % 2], ticket_id=f"isolated-{index}") for index in range(4)]
        def respond(request, **kwargs):
            counts.append(states[-1]["completed"])
            items = json.loads(json.loads(request.data)["messages"][1]["content"])["tickets"]
            rows = [] if len(items) == 4 else [{"id": item["id"], "category": "INVOICE", "confidence": .9} for item in items]
            return io.BytesIO(json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"results": rows})}}]}).encode())
        with patch.object(local_batch, "urlopen", side_effect=respond), \
             patch.object(local_batch, "_configuration", return_value=None):
            rows = local_batch.run(tickets, evaluate.PROVIDERS["local-gemma3-v1"],
                {"LOCAL_LLM_MODEL": CATALOG[1]["model"]}, lambda _: None, progress=states.append)
        self.assertEqual(counts, [0, 0, 2])
        self.assertEqual(states[-1]["completed"], 4)
        self.assertEqual(states[-1]["errors"], 0)
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(state["completed"] <= 4 for state in states))


class EvaluationCLIObservationTests(unittest.TestCase):
    def test_direct_cloud_single_and_batch_calls_share_one_recorded_run(self):
        import inspect
        import sqlite3
        from contextlib import nullcontext, closing
        from dataclasses import replace
        from backend.evaluation import batching
        from backend.observation.tracing import run_scope
        runner = inspect.unwrap(evaluate.run_evaluation)
        for provider, model in (("openai", "gpt-4.1-mini"), ("gemini", "gemini-3.5-flash-lite")):
            for batch in (False, True):
                for inherited in (False, True):
                    with self.subTest(provider=provider, batch=batch, inherited=inherited), tempfile.TemporaryDirectory() as root:
                        root = Path(root)
                        db = root / "observations.sqlite"
                        config = root / "observation.json"
                        config.write_text(json.dumps({"database": {"type": "sqlite", "path": str(db)},
                            "recording": {"enabled": True, "sources": ["evaluation"]}}))
                        limits = replace(batching.MODEL_LIMITS[(provider, model)], max_tickets=1)
                        env = {provider.upper() + "_API_KEY": "isolated-test-key",
                               provider.upper() + "_MODEL": model, "EVALUATION_REQUEST_INTERVAL_SECONDS": "0"}
                        def respond(request, **kwargs):
                            payload = json.loads(request.data)
                            content = (payload["messages"][1]["content"] if provider == "openai"
                                       else payload["contents"][0]["parts"][0]["text"])
                            supplied = json.loads(content)
                            def answer(text):
                                return {"category": "INVOICE" if "invoice" in text else "ACCOUNT", "confidence": .9}
                            output = ({"results": [{"id": item["id"], **answer(item["text"])} for item in supplied["tickets"]]}
                                      if "tickets" in supplied else answer(supplied["ticket"]))
                            if provider == "openai":
                                envelope = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(output)}}],
                                            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}
                            else:
                                envelope = {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(output)}]}}],
                                            "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "totalTokenCount": 5}}
                            response = io.BytesIO(json.dumps(envelope).encode())
                            response.headers = {}
                            response.status = 200
                            return response
                        target = "backend.evaluation.batching.urlopen" if batch else f"backend.llms.{provider}.urlopen"
                        with patch.dict(os.environ, {"OBSERVATION_CONFIG": str(config), "OBSERVATION_DB_PATH": str(db)}), \
                             patch(target, side_effect=respond), \
                             patch.object(batching, "model_limits", return_value=(limits, "isolated", 0)):
                            scope = run_scope("evaluation", original_context=True) if inherited else nullcontext(None)
                            with scope as state:
                                expected_run = state["id"] if state else None
                                results = runner(TICKETS, provider + "-v2", batch=batch, environment=env)
                                if state:
                                    self.assertEqual(_run.get()["id"], expected_run)
                            with closing(sqlite3.connect(db)) as connection:
                                rows = connection.execute("SELECT run_id,model,request_json,error_json FROM observations").fetchall()
                        self.assertTrue(all(row["correct"] for row in results))
                        self.assertEqual(len(rows), 2)
                        self.assertEqual(len({row[0] for row in rows}), 1)
                        if expected_run:
                            self.assertEqual(rows[0][0], expected_run)
                        self.assertEqual({row[1] for row in rows}, {model})
                        metadata = [json.loads(row[2])["_observation"] for row in rows]
                        self.assertTrue(all(item["prompt_version"] == "V2" and item["model"] == model for item in metadata))
                        self.assertEqual([item["ticket_ids"] for item in metadata], [[ticket["ticket_id"]] for ticket in TICKETS])
                        self.assertTrue(all(row[3] is None for row in rows))
                        self.assertIsNone(_run.get())

    def test_invalid_cloud_batch_is_recorded_as_failure(self):
        import inspect
        from backend.evaluation import batching
        response = io.BytesIO(json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": '{"results":[]}'}}]}).encode())
        response.headers = {}
        response.status = 200
        limits = batching.MODEL_LIMITS[("openai", "gpt-4.1-mini")]
        config = {"recording": {"enabled": True, "sources": ["evaluation"]}}
        with patch("backend.observation.tracing._configuration", return_value=config), \
             patch("backend.observation.store.start") as start, \
             patch("backend.observation.store.finish") as finish, \
             patch.object(batching, "urlopen", return_value=response), \
             patch.object(batching, "model_limits", return_value=(limits, "isolated", 0)):
            rows = inspect.unwrap(evaluate.run_evaluation)(TICKETS[:1], "openai-v1", batch=True,
                environment={"OPENAI_API_KEY": "isolated-test-key", "EVALUATION_REQUEST_INTERVAL_SECONDS": "0"})
        self.assertTrue(rows[0]["error"])
        self.assertEqual(start.call_count, 1)
        self.assertEqual(finish.call_count, 1)
        self.assertEqual(finish.call_args.args[3]["type"], "LLMError")
        self.assertEqual(start.call_args.kwargs["request"]["_observation"]["model"], "gpt-4.1-mini")

    def test_disabled_recording_executes_once_without_recursion(self):
        import inspect
        observed = []
        def classify(text, **kwargs):
            observed.append(text)
            return "INVOICE", .9, "openai:gpt-4.1-mini", ""
        with patch("backend.observation.tracing._configuration", return_value=None), \
             patch.object(evaluate, "classify_ticket", side_effect=classify), \
             patch("backend.observation.store.start") as start:
            rows = inspect.unwrap(evaluate.run_evaluation)(TICKETS, "openai-v1", environment={"EVALUATION_REQUEST_INTERVAL_SECONDS": "0"})
        self.assertEqual(len(rows), 2)
        self.assertEqual(len(observed), 2)
        start.assert_not_called()
        self.assertIsNone(_run.get())


class EvaluationDashboardUIParityTests(unittest.TestCase):
    def setUp(self):
        temporary_active_selection(self)

    def test_every_model_prompt_mode_and_batch_selection_renders(self):
        from streamlit.testing.v1 import AppTest
        with tempfile.TemporaryDirectory() as root, \
             patch.object(evaluate, "RESULTS_DIR", Path(root)), \
             patch("backend.llms.local_catalog.installed", return_value=True), \
             patch.object(dashboard, "load_mode_tickets", return_value=(TICKETS, {
                 "file": "validation.csv", "tickets": 2, "rows_in_file": 2,
                 "labels": ["INVOICE", "ACCOUNT"], "labels_unreachable": [],
                 "seed": 42, "per_label": 5,
             })), \
             patch.object(evaluate, "load_env", return_value={}), \
             patch.object(dashboard, "run_evaluation") as runner:
            app = AppTest.from_string("from backend.evaluation.dashboard import main\nmain()", default_timeout=20).run()
            for model in dashboard.evaluation_models({}):
                for prompt in ("V1", "V2", "V3"):
                    for mode in evaluate.MODES:
                        for batch in (False, True):
                            with self.subTest(model=model["id"], prompt=prompt, mode=mode, batch=batch):
                                next(box for box in app.selectbox if box.label == "3. Modell / Verfahren").select(model["id"])
                                next(box for box in app.selectbox if box.label == "2. Prompt-Version").select(prompt)
                                app.radio[0].set_value(mode)
                                app.checkbox[0].set_value(batch)
                                app.run()
                                self.assertFalse(app.exception)
                                self.assertFalse(next(button for button in app.button if button.label == "Evaluation neu ausführen").disabled)
            runner.assert_not_called()

    def test_configuration_page_does_not_change_active_model(self):
        from streamlit.testing.v1 import AppTest
        payload = {"selected": "qwen3", "models": [{**item, "installed": True} for item in CATALOG]}
        with patch("backend.llms.local_catalog.listing", return_value=payload), \
             patch("backend.llms.local_catalog.select") as select, \
             patch.object(evaluate, "load_env", return_value={}):
            app = AppTest.from_file(str(evaluate.PROJECT_ROOT / "backend" / "dashboards" / "settings.py"), default_timeout=30).run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.get("iframe")), 1)
            self.assertIn("PCA-Einbettung", app.get("iframe")[0].proto.srcdoc)
            # Native preview sliders cannot select a provider or change model configuration.
            select.assert_not_called()

    def test_selecting_local_model_runs_and_displays_matching_results(self):
        from streamlit.testing.v1 import AppTest
        method = "local-qwen3-v2"
        model = next(item["model"] for item in CATALOG if item["id"] == "qwen3")
        with tempfile.TemporaryDirectory() as root, \
             patch.object(evaluate, "RESULTS_DIR", Path(root)), \
             patch("backend.llms.local_catalog.installed", return_value=True), \
             patch.object(dashboard, "load_mode_tickets", return_value=(TICKETS, {
                 "file": "validation.csv", "tickets": 2, "rows_in_file": 2,
                 "labels": ["INVOICE", "ACCOUNT"], "labels_unreachable": [],
                 "seed": 42, "per_label": 5,
             })), \
             patch.object(evaluate, "load_env", return_value={}), \
             patch.object(evaluate, "classify_ticket", side_effect=AssertionError("Unexpected provider call")), \
             patch("backend.evaluation.sweep.snapshot", return_value=None), \
             patch("backend.ui.evaluation_table_sources.source_index", return_value={}), \
             patch("backend.evaluation.sweep.create", autospec=True) as create:
            app = AppTest.from_string("from backend.evaluation.dashboard import main\nmain()", default_timeout=20).run()
            self.assertFalse(app.exception)
            models = next(box for box in app.selectbox if box.label == "3. Modell / Verfahren")
            self.assertEqual(len(models.options), 3)
            models.select("local-qwen3")
            next(box for box in app.selectbox if box.label == "2. Prompt-Version").select("V2")
            app.checkbox(key="batch_evaluation").uncheck().run()
            self.assertFalse(app.exception)
            create.assert_not_called()
            next(button for button in app.button if button.label == "Evaluation neu ausführen").click().run()
            self.assertFalse(app.exception)
            create.assert_called_once_with(modes=("smoke",), batch=False, methods=(method,))
            path = evaluate.results_path(method, "smoke", batch=False)
            self.assertFalse(path.exists())

            # A completed single-model worker run publishes this CSV for the next render.
            evaluate.save_results([
                {**ticket, "predicted": ticket["expected"], "confidence": .9, "correct": True,
                 "model_version": f"local:{model}", "prompt_version": "V2"}
                for ticket in TICKETS
            ], path)
            app.run()
            self.assertFalse(app.exception)
            self.assertIn(model, [badge.value for badge in app.success])
            self.assertIn("Prompt: V2", [caption.value for caption in app.caption])
            tickets = next(table.value for table in app.dataframe if "prompt_version" in table.value)
            self.assertEqual(tickets["text"].tolist(), [ticket["text"] for ticket in TICKETS])
            self.assertEqual(set(tickets["prompt_version"]), {"V2"})
            self.assertEqual([(metric.label, metric.value) for metric in app.metric], [
                ("Tickets", "2"), ("Accuracy", "1.00"), ("Macro-F1", "1.00"),
                ("Fehlklassifikationen", "0"),
            ])


if __name__ == "__main__":
    unittest.main()
