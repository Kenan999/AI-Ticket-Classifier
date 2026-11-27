import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from backend.llms import inference as inf

class InferenceSettingsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        (root / "models.json").write_text(json.dumps({"llms": [
            {"id": p, "model_configs": [p + ".json"]} for p in inf.SUPPORTED]}))
        for provider in inf.SUPPORTED:
            (root / (provider + ".json")).write_text(json.dumps({
                "model": provider, "runtime": {"max_output_tokens": 4096,
                "default_temperature": 0, "default_max_tokens": 512, "context_budget_tokens": 8192},
                "fine_tuning": {"training_run_id": None}}))
        self.patch = patch.object(inf, "ROOT", root)
        self.patch.start(); self.addCleanup(self.patch.stop)

    def test_defaults_and_model_isolation(self):
        for provider in inf.SUPPORTED:
            payload = {"generationConfig": {"temperature": 0.2}} if provider == "gemini" else {"temperature": 0.2}
            self.assertEqual(inf.apply(provider, provider, payload), payload)
        inf.save("openai", "openai", {"temperature": 0.7, "max_output_tokens": 100})
        self.assertEqual(inf.apply("openai", "openai", {})["max_completion_tokens"], 100)
        self.assertEqual(inf.apply("openai", "other-model", {}), {})
        self.assertIsNone(inf.definition("openai", "openai")[1]["fine_tuning"]["training_run_id"])

    def test_validation_and_reset(self):
        for value in (True, float("nan"), -1, 2.1):
            with self.assertRaises(ValueError): inf.save("local", "local", {"temperature": value})
        for values in ({"max_output_tokens": 4097}, {"top_k": 1.5}, {"presence_penalty": 1}):
            with self.assertRaises(ValueError): inf.save("local", "local", values)
        inf.save("local", "local", {"top_p": 0.8, "min_p": 0.1, "top_k": 20})
        self.assertEqual(inf.apply("local", "local", {})["top_k"], 20)
        inf.save("local", "local", {})
        self.assertEqual(inf.apply("local", "local", {}), {})

    def test_wire_mapping_and_immutable_snapshot(self):
        inf.save("gemini", "gemini", {"temperature": 0.5, "top_p": 0.9, "max_output_tokens": 200})
        payload = inf.apply("gemini", "gemini", {"generationConfig": {"responseMimeType": "application/json"}})
        inf.save("gemini", "gemini", {"temperature": 1})
        snap = inf.requested("gemini", "gemini", payload)
        self.assertEqual(snap["temperature"], 0.5)
        self.assertEqual(snap["maxOutputTokens"], 200)
        self.assertEqual(snap["responseMimeType"], "application/json")
        self.assertEqual(inf.capabilities("gemini", "gemini")["top_k"], "unknown")
        self.assertTrue(all(v == "unknown" for v in inf.capabilities("openai", "override").values()))

    def test_classifier_transports_receive_saved_overrides(self):
        import io
        from backend.llms.openai import classify_with_openai
        from backend.llms.gemini import classify_with_gemini
        from backend.llms.local import classify_with_local
        from backend.core.categories import DATASET_CATEGORIES
        result = json.dumps({"category": "ACCOUNT", "confidence": 0.9})
        for provider, classify in (("openai", classify_with_openai), ("gemini", classify_with_gemini), ("local", classify_with_local)):
            inf.save(provider, provider, {"temperature": 0.65, "max_output_tokens": 123, "top_p": 0.85})
            captured = []
            def transport(request, **kwargs):
                captured.append(json.loads(request.data))
                envelope = {"candidates": [{"content": {"parts": [{"text": result}]}}]} if provider == "gemini" else {"choices": [{"message": {"content": result}}]}
                return io.BytesIO(json.dumps(envelope).encode())
            with patch("backend.llms." + provider + ".urlopen", side_effect=transport), patch("backend.observation.tracing._configuration", return_value=None):
                options = {"categories": DATASET_CATEGORIES, "model": provider}
                if provider != "local": options["api_key"] = "test-key"
                classify("account locked", **options)
            actual = captured[0].get("generationConfig", captured[0])
            self.assertEqual(actual["temperature"], 0.65)
            key = "maxOutputTokens" if provider == "gemini" else "max_tokens" if provider == "local" else "max_completion_tokens"
            self.assertEqual(actual[key], 123)
