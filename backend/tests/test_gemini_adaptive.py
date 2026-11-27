"""Offline adversarial tests for staged Gemini batch recovery; no API calls."""
import importlib.util
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from backend.evaluation import batching
from backend.llms.retry import LLMError
from backend.evaluation.cancel import EvaluationCancelled

try:
    from backend.evaluation import gemini_adaptive as adaptive
except ImportError:
    # Support offline verification of the staged implementation before install.
    p = Path(__file__).resolve().parent / "gemini_adaptive.py"
    spec = importlib.util.spec_from_file_location("staged_gemini_adaptive", p)
    adaptive = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adaptive)


class GeminiAdaptiveTests(unittest.TestCase):
    def setUp(self):
        adaptive._COOLDOWN.clear()
        self.tickets = [{"text": f"ticket {n}"} for n in range(45)]
        self.method = {"provider": "gemini", "prompt_version": "V1"}
        self.env = {
            "GEMINI_MODEL": "gemini-3.1-flash-lite",
            "GEMINI_API_KEY": "synthetic-no-api-calls",
            "EVALUATION_REQUEST_INTERVAL_SECONDS": "0",
            "EVALUATION_BATCH_TIMEOUT_SECONDS": "2",
            "EVALUATION_RETRY_BUDGET_SECONDS": "5",
        }
        self.stats = []
        self.events = []
        self.calls = []
        self.pat = patch.object(adaptive, "model_limits",
                                side_effect=lambda p, m, k, limits: (limits, "offline", 0))
        self.pat.start()
        self.addCleanup(self.pat.stop)
        self.cat = patch.object(adaptive, "configured_categories", return_value=["ORDER", "ACCOUNT"])
        self.cat.start()
        self.addCleanup(self.cat.stop)

    def _run(self, fake, tickets=None, fail_fast=True):
        self.calls = []
        def invoke(items, **kwargs):
            self.calls.append((len(items), tuple(row["id"] for row in items),
                               kwargs["limits"].answer_tokens_per_ticket))
            # Mimic a real counted physical request, without network.
            kwargs["on_attempt"]()
            return fake(items, **kwargs)
        with patch.object(batching, "request_batch", side_effect=invoke):
            return adaptive.run(tickets or self.tickets, self.method, self.env,
                                lambda seconds: None,
                                progress=self.stats.append,
                                stop_on_error=fail_fast,
                                request_outcome=self.events.append)

    @staticmethod
    def success(items, **_):
        return [("ORDER" if int(row["id"]) % 2 == 0 else "ACCOUNT", .9)
                for row in items]

    def test_normal_45_preserved_one_call(self):
        rows = self._run(self.success)
        self.assertEqual(len(rows), 45)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(self.stats[-1]["retries"], 0)
        self.assertEqual(self.events, [{"number": 1, "status": "success",
                                        "tickets": 45, "attempts": 1}])

    def test_500_malformed_recovers_via_250_250_in_order(self):
        self.tickets = [{"text": f"ticket {n}"} for n in range(500)]
        def behave(items, **kw):
            if len(items) > 250:
                raise LLMError("Batch response could not be decoded or had an invalid structure")
            return self.success(items)
        rows = self._run(behave)
        self.assertEqual([x[0] for x in rows[:6]], ["ORDER", "ACCOUNT"] * 3)
        self.assertEqual(len(rows), 500)
        self.assertFalse(any(r[3] for r in rows))
        self.assertEqual([x[0] for x in self.calls], [500, 250, 250])
        self.assertEqual(self.stats[-1]["requests"], 3)
        self.assertEqual(self.stats[-1]["retries"], 2)
        self.assertEqual(self.events[0]["status"], "success")
        self.assertEqual(self.events[0]["attempts"], 3)

    def test_35_503_recovers_from_smaller_batches(self):
        self.env["GEMINI_MODEL"] = "gemini-3.5-flash-lite"
        def behave(items, **kwargs):
            if len(items) > 23:
                raise LLMError("gemini temporary error (HTTP 503); retries exhausted")
            return self.success(items)
        rows = self._run(behave)
        self.assertEqual([x[0] for x in self.calls], [45, 22, 23])
        self.assertEqual(len(rows), 45)
        self.assertFalse(any(r[3] for r in rows))
        self.assertEqual(self.events[0]["attempts"], 3)
        self.assertNotIn("gemini-3.5-flash-lite", adaptive._COOLDOWN)

    def test_persistent_503_bounded_fail_fast_and_circuit_breaker(self):
        self.env["GEMINI_MODEL"] = "gemini-3.5-flash-lite"
        def fail(items, **kwargs):
            raise LLMError("gemini temporary error (HTTP 503); retries exhausted")
        rows = self._run(fail)
        self.assertEqual(len(rows), 45)
        self.assertTrue(all(r[3] for r in rows))
        self.assertLessEqual(len(self.calls), adaptive.MAX_BATCH_CALLS_PER_BATCH)
        self.assertEqual(len(self.events), 1)
        self.assertEqual(self.events[0]["status"], "failed")
        self.assertIn("gemini-3.5-flash-lite", adaptive._COOLDOWN)

    def test_more_than_25_attempts_are_available_for_persistent_503(self):
        self.env["GEMINI_MODEL"] = "gemini-3.5-flash-lite"
        rows = self._run(lambda items, **kw: (_ for _ in ()).throw(
            LLMError("gemini temporary error (HTTP 503); retries exhausted")))
        self.assertEqual(len(rows), 45)
        self.assertTrue(all(row[3] for row in rows))
        self.assertGreater(len(self.calls), 25)
        self.assertEqual(len(self.calls), adaptive.MAX_PHYSICAL_ATTEMPTS_PER_BATCH)
        self.assertEqual(self.events[0]["status"], "failed")
        self.assertEqual(self.events[0]["attempts"], adaptive.MAX_PHYSICAL_ATTEMPTS_PER_BATCH)

    def test_total_30_attempt_cap_includes_transport_retries(self):
        self.env["GEMINI_MODEL"] = "gemini-3.5-flash-lite"
        def fail_with_internal_retries(items, on_attempt, **kw):
            on_attempt()
            on_attempt()
            raise LLMError("gemini temporary error (HTTP 503); retries exhausted")
        rows = self._run(fail_with_internal_retries)
        self.assertEqual(len(rows), 45)
        self.assertTrue(all(row[3] for row in rows))
        self.assertLessEqual(len(self.calls), 30)
        self.assertEqual(self.stats[-1]["requests"], 30)
        self.assertEqual(self.events[0]["attempts"], 30)

    def test_http_429_401_and_quota_never_split(self):
        for msg in ("gemini rate limit (HTTP 429); retries exhausted",
                    "gemini request failed (HTTP 401)",
                    "gemini quota exhausted (HTTP 429)"):
            with self.subTest(msg=msg):
                self.stats.clear();self.events.clear();self.calls.clear()
                rows=self._run(lambda items, **kw: (_ for _ in ()).throw(LLMError(msg)))
                self.assertEqual(len(self.calls), 1)
                self.assertEqual(len(rows),45)
                self.assertTrue(all(r[3] for r in rows))

    def test_format_retry_with_larger_output_budget(self):
        self.tickets = [{"text": f"ticket {n}"} for n in range(45)]
        def behave(items, limits, **kw):
            if limits.answer_tokens_per_ticket <=128:
                raise LLMError("Incomplete batch response")
            return self.success(items)
        rows = self._run(behave)
        self.assertEqual([x[0] for x in self.calls], [45,45])
        self.assertGreater(self.calls[1][2], self.calls[0][2])
        self.assertEqual(self.events[0]["attempts"],2)
        self.assertFalse(any(r[3] for r in rows))

    def test_cancellation_propagates_not_recorded_as_error(self):
        def cancelled(items, **kw):
            raise EvaluationCancelled("Cancelled")
        with self.assertRaises(EvaluationCancelled):
            self._run(cancelled)
        self.assertFalse(self.events)

    def test_model_pinning_only_gemini_3_1_and_3_5(self):
        self.env["GEMINI_MODEL"] = "gpt-4.1-mini"
        with self.assertRaisesRegex(ValueError,"pinned"):
            self._run(self.success)
        self.env["GEMINI_MODEL"] = "gemini-3.1-flash-lite"
        method = self.method
        self.method = {"provider":"openai","prompt_version":"V1"}
        with self.assertRaisesRegex(ValueError,"pinned"):
            self._run(self.success)
        self.method=method

    def test_http_retries_included_in_status(self):
        def behave(items, on_attempt, **kw):
            on_attempt();on_attempt()
            return self.success(items)
        rows=self._run(behave)
        self.assertEqual(self.stats[-1]["requests"],3)
        self.assertEqual(self.stats[-1]["retries"],2)
        self.assertEqual(self.events[0]["attempts"],3)
        self.assertEqual(len(rows),45)

    def test_following_batches_adapt_after_large_format_error(self):
        self.tickets = [{"text": f"ticket {n}"} for n in range(1200)]
        def behave(items, **kw):
            if len(items)>250:
                raise LLMError("Batch response could not be decoded or had an invalid structure")
            return self.success(items)
        rows=self._run(behave,tickets=self.tickets)
        self.assertEqual(len(rows),1200)
        self.assertFalse(any(r[3] for r in rows))
        self.assertEqual(self.calls[0][0],500)
        # Once the 500-ticket failure is detected, the next 500-ticket
        # initial batch is split proactively into subgroups <=250.
        self.assertEqual([x[0] for x in self.calls].count(500),1)
        self.assertEqual(len(self.events),3)
        self.assertTrue(all(x["status"]=="success" for x in self.events))


if __name__=="__main__":
    unittest.main()
