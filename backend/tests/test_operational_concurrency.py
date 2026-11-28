"""Offline concurrency checks, no API calls, customer data, or shared history."""
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.llm_usage_comparison import concurrency_benchmark as benchmark
from backend.llm_usage_comparison.simulator import available_models


class OperationalConcurrencyTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.TemporaryDirectory()
        self.addCleanup(self.root.cleanup)
        self.path = Path(self.root.name) / "operational.sqlite3"
        self.models = available_models(include_archived=True)
        self.model = next(m for m in self.models if m["model"] == "gpt-4.1")
        self.provider = self.model["provider"]
        self.name = self.model["model"]

    def test_one_two_three_independent_simultaneous_requests(self):
        state = {"active": 0, "peak": 0, "messages": []}
        lock = threading.Lock()

        def fake_send(provider, model, ticket, settings, *, timeout):
            with lock:
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
                state["messages"].append(ticket)
            time.sleep(0.025)
            with lock:
                state["active"] -= 1
            return True

        results = benchmark.run_benchmark(
            self.provider, self.name, {"temperature": .5},
            transport=fake_send, levels=(1, 2, 3),
        )
        self.assertEqual([r["concurrency"] for r in results], [1, 2, 3])
        self.assertEqual([r["requests"] for r in results], [1, 2, 3])
        self.assertEqual([r["succeeded"] for r in results], [1, 2, 3])
        self.assertEqual([r["errors"] for r in results], [0, 0, 0])
        self.assertEqual(state["peak"], 3)
        self.assertEqual(len(state["messages"]), 6)
        self.assertEqual(len(set(state["messages"])), 3)
        self.assertTrue(all(r["wall_s"] < .5 for r in results))

        benchmark.save_benchmark(results, self.path)
        saved = benchmark.latest_results(self.path)
        self.assertEqual(len(saved), 3)
        self.assertEqual([row["succeeded"] for row in saved], [1, 2, 3])
        # Only timings and settings are stored, never actual ticket text.
        self.assertNotIn(benchmark.TICKETS[0], self.path.read_bytes().decode("latin1"))

    def test_errors_timeouts_and_invalid_response_are_not_hidden(self):
        def fake_send(provider, model, ticket, settings, *, timeout):
            if ticket == benchmark.TICKETS[0]:
                return True
            if ticket == benchmark.TICKETS[1]:
                raise TimeoutError("No response")
            raise ValueError("Invalid classification JSON")

        checks = benchmark.run_benchmark(
            self.provider, self.name, {}, transport=fake_send,
        )
        self.assertEqual([(row["succeeded"], row["errors"]) for row in checks],
                         [(1, 0), (1, 1), (1, 2)])
        self.assertEqual(checks[2]["timeouts"], 1)
        self.assertEqual(checks[2]["invalid"], 1)
        self.assertEqual(checks[2]["requests"], 3)

    def test_payload_preview_applies_to_one_request_not_saved_config(self):
        from backend.llms.inference import definition
        settings = {"temperature": .7, "max_output_tokens": 128, "top_p": .9}
        path, _ = definition(self.provider, self.name)
        original = path.read_bytes()
        payload = benchmark.payload_for(self.provider, self.name,
                                        benchmark.TICKETS[0], settings)
        self.assertEqual(payload["model"], self.name)
        self.assertEqual(payload["temperature"], .7)
        self.assertEqual(payload["max_completion_tokens"], 128)
        self.assertEqual(payload["top_p"], .9)
        self.assertEqual(len(payload["messages"]), 2)
        self.assertEqual(original, path.read_bytes())
        for token in ("smoke", "validation", "final"):
            self.assertNotIn(token + ".csv", json.dumps(payload))

    def test_gemini_and_local_wire_parameters(self):
        g = next(m for m in self.models if m["provider"] == "gemini")
        l = next(m for m in self.models if m["provider"] == "local")
        gemini = benchmark.payload_for("gemini", g["model"],
            benchmark.TICKETS[0], {"temperature": .6, "max_output_tokens": 128})
        self.assertEqual(gemini["generationConfig"]["maxOutputTokens"], 128)
        self.assertEqual(gemini["generationConfig"]["temperature"], .6)
        local = benchmark.payload_for("local", l["model"],
            benchmark.TICKETS[0], {"top_k": 22, "max_output_tokens": 256})
        self.assertEqual(local["top_k"], 22)
        self.assertEqual(local["max_tokens"], 256)
        with self.assertRaises(ValueError):
            benchmark.payload_for("openai", self.name, "x", {"top_k": 15})


if __name__ == "__main__":
    unittest.main()
