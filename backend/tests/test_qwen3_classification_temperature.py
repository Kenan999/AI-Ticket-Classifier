"""Keep Qwen3's default single-ticket and evaluation sampling consistent.

No model process or external provider is needed for these transport tests.
Saved inference overrides remain supported and are tested separately.
"""
import io
import json
import unittest
from unittest.mock import patch

from backend.core.categories import DATASET_CATEGORIES
from backend.llms import inference
from backend.llms.local import classify_with_local

QWEN3 = "mlx-community/Qwen3-4B-Instruct-2507-4bit"


class Qwen3ClassificationTemperatureTests(unittest.TestCase):
    def test_qwen3_default_inference_config_is_zero(self):
        _, config = inference.definition("local", QWEN3)
        self.assertIsNotNone(config)
        self.assertEqual(config["runtime"]["default_temperature"], 0)
        self.assertEqual(config["inference"]["temperature"], 0)

    def test_local_evaluation_batch_temperature_remains_zero_after_overrides(self):
        # local_batch.py declares temperature=0 before calling inference.apply.
        evaluation_payload = {"model": QWEN3, "stream": False,
                              "temperature": 0, "max_tokens": 256}
        actual = inference.apply("local", QWEN3, evaluation_payload)
        self.assertEqual(actual["temperature"], 0)
        self.assertEqual(actual["max_tokens"], 256)

    def test_local_single_ticket_sends_zero_on_the_wire(self):
        captured = []
        answer = json.dumps({"category": "ACCOUNT", "confidence": 0.9})

        def local_reply(request, **_kwargs):
            captured.append(json.loads(request.data))
            return io.BytesIO(json.dumps({"choices": [
                {"message": {"content": answer}}]}).encode())

        with patch("backend.llms.local.urlopen", side_effect=local_reply), \
             patch("backend.observation.tracing._configuration", return_value=None):
            result = classify_with_local(
                "I cannot log in to my account", categories=DATASET_CATEGORIES,
                model=QWEN3, endpoint="http://127.0.0.1:18642/v1/chat/completions")
        self.assertEqual(result.category, "ACCOUNT")
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["temperature"], 0)

    def test_single_ticket_declares_temperature_before_saved_overrides(self):
        # A saved override could be changed in the future; verify this call
        # site is explicit instead of falling back to the MLX server default.
        captured = []
        answer = json.dumps({"category": "ACCOUNT", "confidence": 0.9})

        def local_reply(request, **_kwargs):
            captured.append(json.loads(request.data))
            return io.BytesIO(json.dumps({"choices": [
                {"message": {"content": answer}}]}).encode())

        with patch("backend.llms.inference.apply", side_effect=lambda _p, _m, body: body), \
             patch("backend.llms.local.urlopen", side_effect=local_reply), \
             patch("backend.observation.tracing._configuration", return_value=None):
            classify_with_local("Account locked", categories=DATASET_CATEGORIES,
                                model=QWEN3,
                                endpoint="http://127.0.0.1:18642/v1/chat/completions")
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["temperature"], 0)


if __name__ == "__main__":
    unittest.main()
