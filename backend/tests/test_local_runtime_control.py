"""Owner-local start/stop controls; all test transports are isolated or mocked."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.app import create_app
from backend.tests.fixtures import active_selection
from backend.llms.local import control


class RuntimeControlTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        active_selection(self, self.folder)
        self.app = create_app(review_path=self.folder / "reviews.csv")
        self.app.config["TESTING"] = True
        self.client = self.app.test_client()
        self.headers = {
            "Origin": "http://127.0.0.1:8015",
            "X-Local-Runtime-Control": "explicit",
        }

    def test_local_browser_can_stop_and_start_only_own_qwen(self):
        body = {"action": "stop", "model_id": "local:qwen3"}
        with patch("backend.llms.local.control.stop", return_value={
            "state": "stopped", "detail": "Local model process stopped"
        }) as stop, patch("backend.llms.local.control.start") as start:
            res = self.client.post("/local-runtime-control", json=body, headers=self.headers)
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json["state"], "stopped")
            stop.assert_called_once()
            start.assert_not_called()
        body["action"] = "start"
        with patch("backend.llms.local.control.start", return_value={
            "state": "running", "detail": "Local model runtime started"
        }) as start:
            res = self.client.post("/local-runtime-control", json=body, headers=self.headers)
            self.assertEqual(res.status_code, 200)
            self.assertEqual(res.json["state"], "running")
            start.assert_called_once()
        self.assertEqual(res.headers["Cache-Control"], "no-store")

    def test_rejects_remote_csrf_cloud_and_unknown_models(self):
        request = {"action": "stop", "model_id": "local:qwen3"}
        with patch("backend.llms.local.control.stop") as stop:
            for headers, ip in (
                ({}, "127.0.0.1"),
                ({"Origin": "http://127.0.0.1:8015"}, "127.0.0.1"),
                ({"Origin": "https://evil.invalid",
                  "X-Local-Runtime-Control": "explicit"}, "127.0.0.1"),
                (self.headers, "192.168.1.10"),
                ({"Origin": "http://127.0.0.1:9999",
                  "X-Local-Runtime-Control": "explicit"}, "127.0.0.1"),
            ):
                with self.subTest(headers=headers, addr=ip):
                    res = self.client.post("/local-runtime-control", json=request,
                                           headers=headers, environ_base={"REMOTE_ADDR": ip})
                    self.assertEqual(res.status_code, 403)
            for payload in (
                {"action": "stop", "model_id": "openai:gpt-4.1"},
                {"action": "stop", "model_id": "gemini"},
                {"action": "stop", "model_id": "local:gemma3"},
            ):
                with self.subTest(payload=payload):
                    res = self.client.post("/local-runtime-control", json=payload,
                                           headers=self.headers)
                    self.assertEqual(res.status_code, 400)
            for payload in (
                {"action": "delete", "model_id": "local:qwen3"},
                {"action": "stop", "model_id": "local:qwen3", "command": "rm -rf"},
                {"action": "stop"},
            ):
                res = self.client.post("/local-runtime-control", json=payload,
                                       headers=self.headers)
                self.assertEqual(res.status_code, 400)
            stop.assert_not_called()

    def test_stop_requires_authenticated_runtime_and_actual_offline_state(self):
        with patch.object(control, "available", side_effect=[True, False]), patch.object(
                control, "_token", return_value="private-test-token"), patch.object(
                control, "_request", return_value=(202, b"")) as send:
            result = control.stop()
        self.assertEqual(result["state"], "stopped")
        send.assert_called_once_with("POST", "/_internal/stop", token="private-test-token")
        with patch.object(control, "available", return_value=True), patch.object(
                control, "_token", return_value=None):
            with self.assertRaises(control.RuntimeControlError):
                control.stop()

    def test_start_launches_only_known_runtime_from_private_venv(self):
        root = self.folder
        executable = root / "results/local_ai_venv/bin/python"
        executable.parent.mkdir(parents=True)
        executable.touch()
        with patch.object(control, "ROOT", root), patch.object(
                control, "RUNTIME_LOG", root / "results/local_runtime_ui.log"), patch.object(
                control, "address", return_value=("127.0.0.1", 18642)), patch.object(
                control, "available", side_effect=[False, True]), patch(
                "backend.llms.local.control.subprocess.Popen") as proc:
            state = control.start()
        self.assertEqual(state["state"], "running")
        args, kwargs = proc.call_args
        self.assertEqual(args[0], [str(executable), "-m", "backend.llms.local.runtime"])
        self.assertEqual(kwargs["cwd"], root)
        self.assertEqual(kwargs["env"]["LOCAL_LLM_PORT"], "18642")
        self.assertTrue(kwargs["start_new_session"])
        self.assertNotIn("OPENAI_API_KEY", kwargs["env"])


if __name__ == "__main__":
    unittest.main()


class CloudModelTestControlTests(unittest.TestCase):
    """Cloud Stop changes only local routing, never external provider state."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        active_selection(self, self.folder)
        from backend.llms import model_test_control
        state_override = patch.object(
            model_test_control, "STATE_PATH", self.folder / "model-test-stops.json")
        state_override.start()
        self.addCleanup(state_override.stop)
        self.app = create_app(review_path=self.folder / "reviews.csv")
        self.app.config["TESTING"] = True
        self.client = self.app.test_client()
        self.headers = {
            "Origin": "http://127.0.0.1:8015",
            "X-Local-Runtime-Control": "explicit",
        }

    def invoke(self, model_id, action="stop", headers=None, addr="127.0.0.1"):
        return self.client.post(
            "/cloud-model-test-control", json={"action": action, "model_id": model_id},
            headers=self.headers if headers is None else headers,
            environ_base={"REMOTE_ADDR": addr},
        )

    def activate(self):
        from backend.llms.classification_priority import save_order
        save_order(self.app.config["CLASSIFICATION_PRIORITY_PATH"], [
            {"provider": "gemini", "model_id": "gemini"},
            {"provider": "openai", "model_id": "openai:gpt-4.1"},
            {"provider": "local", "model_id": "local:qwen3"},
        ])

    def test_requires_active_priority_and_owner_local_origin(self):
        from backend.llms.model_test_control import is_stopped
        missing = self.invoke("gemini")
        self.assertEqual(missing.status_code, 409)
        self.assertFalse(is_stopped("gemini"))
        self.activate()
        for headers, ip in [
            ({}, "127.0.0.1"),
            ({"Origin": "https://attacker.invalid",
              "X-Local-Runtime-Control": "explicit"}, "127.0.0.1"),
            (self.headers, "192.168.1.24"),
        ]:
            with self.subTest(headers=headers, addr=ip):
                self.assertEqual(self.invoke("gemini", headers=headers, addr=ip).status_code, 403)
                self.assertFalse(is_stopped("gemini"))

    def test_only_registered_cloud_models_can_be_stopped(self):
        from backend.llms.model_test_control import stopped_ids, is_stopped
        self.activate()
        for model in ("local:qwen3", "local:gemma3", "openai:gpt-4.1-mini", "gemini:unknown"):
            with self.subTest(model=model):
                self.assertEqual(self.invoke(model).status_code, 400)
        for model in ("gemini", "openai:gpt-4.1"):
            response = self.invoke(model)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json["state"], "test_stopped")
            self.assertFalse(response.json["provider_stopped"])
            self.assertTrue(is_stopped(model))
        self.assertEqual(stopped_ids(), {"gemini", "openai:gpt-4.1"})
        self.assertEqual(self.invoke("gemini", action="start").status_code, 200)
        self.assertEqual(stopped_ids(), {"openai:gpt-4.1"})

    def test_metadata_flags_test_stopped_without_external_cloud_request(self):
        from backend.llms.connectivity import statuses
        from backend.llms.local_catalog import selection_options
        self.activate()
        self.assertEqual(self.invoke("gemini").status_code, 200)
        models = [x for x in selection_options() if x["id"] in ("gemini", "openai:gpt-4.1")]
        # Model connectivity may still check other enabled cloud models. But it
        # must not send even a metadata request to a locally stopped model.
        with patch("backend.llms.connectivity._metadata", return_value=None) as remote:
            state = statuses(models=models)["models"]
        self.assertEqual(state[0]["status"], "test_stopped")
        self.assertEqual(state[1]["status"], "unverified")
        self.assertEqual(remote.call_count, 1)


if __name__ == "__main__":
    unittest.main()
