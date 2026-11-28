"""Finding 3: controls, response provenance, isolated SQLite. No real model calls."""
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from backend.llms import inference
from backend.llms.local import runtime
from backend.observation import store


class LocalInferenceHistoryControls(unittest.TestCase):
    def test_validation_and_snapshot(self):
        model = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
        controls = {
            "repetition_penalty": 1.2, "seed": 1234, "stop": ["END", "\nSTOP"],
            "temperature": .7, "top_p": .8, "top_k": 4, "min_p": .1,
        }
        self.assertEqual(inference.validate("local", model, controls), controls)
        # Saved per-model overrides intentionally take precedence over call-site
        # defaults; the snapshot must reflect the effective transport payload.
        _, config = inference.definition("local", model)
        expected = {**controls, **config.get("inference", {})}
        payload = inference.apply("local", model, {"model": model, **controls})
        recorded = inference.requested("local", model, payload)
        for key, value in expected.items():
            self.assertEqual(recorded[key], value)
        for bad in [
            {"seed": -1}, {"seed": True}, {"seed": 2**32},
            {"repetition_penalty": 0}, {"stop": [""]},
            {"stop": ["X"] * 5}, {"stop": ["X", "X"]}, {"stop": "bad"},
            {"stop": [12]}, {"stop": ["a" * 129]},
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                inference.validate("local", model, bad)

    def test_runtime_stop_seed_repetition_and_json(self):
        model = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
        selected = next(item for item in runtime.CATALOG if item["model"] == model)
        fake_core = types.ModuleType("mlx.core")
        fake_core.random = SimpleNamespace(seed=lambda value: seeded.append(value))
        fake_core.clear_cache = lambda: None
        fake_mlx = types.ModuleType("mlx")
        fake_mlx.core = fake_core
        fake_sampler = types.ModuleType("mlx_lm.sample_utils")
        fake_sampler.make_sampler = lambda **k: sampler_args.append(k) or "sampler"
        fake_sampler.make_logits_processors = lambda **k: processor_args.append(k) or ["processor"]
        fake_lm = types.ModuleType("mlx_lm")
        fake_lm.load = lambda path: ("fake-model", SimpleNamespace(
            apply_chat_template=lambda *a, **kw: [1, 2, 3]))
        def stream(model_obj, tokenizer, prompt, **kwargs):
            streaming.append(kwargs)
            for segment in segments:
                yield SimpleNamespace(text=segment,
                    prompt_tokens=3, generation_tokens=len(streamed_tokens),
                    finish_reason="stop")
        fake_lm.stream_generate = stream
        seeded, sampler_args, processor_args, streaming, streamed_tokens = [], [], [], [], [0, 1, 2]
        segments = ['{"answer":"OK"}HALF', 'STOP rest']
        modules = {"mlx": fake_mlx, "mlx.core": fake_core,
                   "mlx_lm": fake_lm, "mlx_lm.sample_utils": fake_sampler}
        with patch.dict(sys.modules, modules), \
             patch.object(runtime, "installed", return_value=True), \
             patch.dict(runtime.CURRENT, {"id": selected["id"],
                         "model": "fake-model", "tokenizer": SimpleNamespace(
                             apply_chat_template=lambda *a, **kw: [1,2,3])}):
            result = runtime.complete({"model": model,
                "messages": [{"role":"user", "content":"Return JSON"}],
                "max_tokens":50, "temperature":0.7,
                "seed": 42, "repetition_penalty":1.2,
                "top_p":0.8, "top_k":10, "min_p":0.1,
                "stop":["HALFSTOP"], "response_format":{"type":"json_object"}})
        self.assertEqual(result["choices"][0]["message"]["content"], '{"answer":"OK"}')
        self.assertEqual(result["choices"][0]["finish_reason"], "stop")
        self.assertEqual(result["_inference"]["seed"], 42)
        self.assertEqual(result["_inference"]["stop_matched"], "HALFSTOP")
        self.assertFalse(result["_inference"]["constrained_decoding"])
        self.assertEqual(result["_inference"]["json_mode"], "validated_post_generation")
        self.assertEqual(seeded, [42])
        self.assertEqual(processor_args, [{"repetition_penalty": 1.2}])
        self.assertEqual(len(streaming), 1)
        self.assertIn("logits_processors", streaming[0])

    def test_observation_logs_requested_and_effective_without_polluting_history(self):
        model = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "test-observation.sqlite3"
            config = {"database": {"type": "sqlite", "path": str(path)},
                      "recording": {}, "pricing": {}}
            payload = {"model":model, "temperature":.7, "max_tokens":64,
                       "repetition_penalty":1.1, "seed":10,
                       "stop":["<DONE>"], "top_p":.8}
            with patch.dict(os.environ, {"OBSERVATION_DB_PATH":str(path),
                                          "EVALUATION_DB_PATH":str(Path(temp)/"eval.sqlite3")}):
                store.start(config, ident="controlled-test", source="chat", provider="local",
                            model=model, request={"payload":payload,"stage":"chat-response"},
                            run_id="isolated-test", created_at=store.timestamp())
                store.finish(config, "controlled-test", response={
                    "provider_response": {"_inference":{
                        "seed":10,"repetition_penalty":1.1,"stop":["<DONE>"],
                        "json_mode":"not_requested","constrained_decoding":False},
                        "choices":[{"finish_reason":"stop"}]},
                    "usage":{"prompt_tokens":2,"completion_tokens":1,"total_tokens":3}
                }, error=None, completed_at=store.timestamp())
            with sqlite3.connect(path) as db:
                request, response = db.execute(
                    "SELECT request_json,response_json FROM observations WHERE id='controlled-test'"
                ).fetchone()
            request = json.loads(request)
            response = json.loads(response)
            self.assertEqual(request["_observation"]["requested_inference"]["seed"], 10)
            self.assertEqual(request["_observation"]["requested_inference"]["stop"], ["<DONE>"])
            self.assertEqual(response["_observation"]["effective_inference"]["seed"], 10)
            self.assertEqual(response["_observation"]["effective_inference"]["repetition_penalty"], 1.1)


if __name__ == "__main__":
    unittest.main()
