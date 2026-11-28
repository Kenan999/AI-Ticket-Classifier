"""Offline checks for concurrent evaluation lanes, multi-select planning and stop controls."""
import os
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.evaluation import sweep
from backend.tests.fixtures import active_selection
from backend.evaluation.cancel import EvaluationCancelled


def fake_result(method):
    return {
        "ticket_id": "synthetic-one",
        "text": "synthetic fixture",
        "expected": "INVOICE",
        "predicted": "INVOICE",
        "confidence": 0.9,
        "model_version": method,
        "prompt_version": "V1",
        "correct": True,
        "error": "",
    }


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        active_selection(self, self.tmp.name)
        self.config = patch.dict(os.environ, {
            "EVALUATION_SWEEP_DB_PATH": str(Path(self.tmp.name) / "sweep.sqlite"),
            "EVALUATION_SWEEP_RESULTS_DIR": str(Path(self.tmp.name) / "csv"),
        })
        self.config.start()

    def tearDown(self):
        self.config.stop()
        self.tmp.cleanup()

    def test_active_three_models_keep_all_prompt_versions_and_test_types(self):
        # The old eight-model registry remains available to archived test code.
        self.assertEqual(len(sweep.model_choices(include_archived=True)), 8)
        one = sweep.plan(("smoke",))
        self.assertEqual(len(one), 9)
        self.assertEqual(len(sweep.plan(("final",))), 9)
        self.assertEqual(len(sweep.plan(("smoke", "validation"))), 18)
        all_tasks = sweep.plan(("smoke", "validation", "final"))
        self.assertEqual(len(all_tasks), 27)
        self.assertEqual({t["prompt"] for t in all_tasks}, {"V1", "V2", "V3"})
        self.assertEqual({t["mode"] for t in all_tasks}, {"smoke", "validation", "final"})
        self.assertEqual({t["provider"] for t in all_tasks}, set(sweep.LANES))
        self.assertEqual(len({t["method"] for t in all_tasks}), 9)
        self.assertEqual(
            [t["provider"] for t in all_tasks],
            sorted([t["provider"] for t in all_tasks],
                   key=lambda p: sweep.LANES.index(p)))
        with self.assertRaises(ValueError):
            sweep.plan(())
        with self.assertRaises(ValueError):
            sweep.plan(("smoke", "smoke"))
        with self.assertRaises(ValueError):
            sweep.plan(("unknown",))

    def test_single_normal_model_runs_exactly_one_method(self):
        tasks = sweep.plan(("validation",), methods=("openai-gpt41-v2",))
        self.assertEqual(len(tasks), 1)
        self.assertEqual(
            (tasks[0]["model"], tasks[0]["prompt"], tasks[0]["mode"]),
            ("gpt-4.1", "V2", "validation"),
        )
        job = sweep.create(("validation",), methods=("openai-gpt41-v2",),
                           spawn=False)
        status = sweep.snapshot(job)
        self.assertEqual(status["job"]["kind"], "single")
        self.assertEqual(len(status["tasks"]), 1)
        self.assertEqual(status["tasks"][0]["method"], "openai-gpt41-v2")

    def test_three_provider_lanes_overlap_but_models_in_each_lane_are_serial(self):
        methods = (
            "local-qwen3-v1", "local-gemma3-v1",
            "openai-v1", "openai-gpt41-v1",
            "gemini-v1", "gemini-gemini31flashlite-v1",
        )
        lock = threading.Lock()
        concurrent = {}
        max_per_lane = {}
        total_active = 0
        max_total = 0
        seen = []
        def evaluate(tickets, provider, **kwargs):
            nonlocal total_active, max_total
            lane = sweep.PROVIDERS[provider]["provider"]
            with lock:
                concurrent[lane] = concurrent.get(lane, 0) + 1
                max_per_lane[lane] = max(max_per_lane.get(lane, 0), concurrent[lane])
                total_active += 1
                max_total = max(max_total, total_active)
                seen.append(provider)
            time.sleep(0.05)
            with lock:
                concurrent[lane] -= 1
                total_active -= 1
            return [fake_result(provider)]
        job = sweep.create(("smoke",), methods=methods, spawn=False)
        with patch.object(sweep,"run_evaluation",side_effect=evaluate), \
             patch.object(sweep,"load_mode_tickets",return_value=([{"ticket_id":"synthetic-one"}],{})), \
             patch.object(sweep,"load_env",return_value={}):
            sweep.run(job)
        result = sweep.snapshot(job)
        self.assertEqual(len(seen), 6)
        self.assertEqual(max_per_lane, {"local":1, "openai":1, "gemini":1})
        self.assertGreaterEqual(max_total, 2)
        self.assertLessEqual(max_total, 3)
        self.assertEqual(result["job"]["status"], "completed")
        self.assertTrue(all(t["status"]=="completed" for t in result["tasks"]))
        self.assertTrue(all(Path(t["result_file"]).is_file() for t in result["tasks"]))
        self.assertEqual(len({t["result_file"] for t in result["tasks"]}), 6)

    def test_stop_one_queued_item_and_one_lane_without_stopping_others(self):
        methods = ("openai-v1","openai-v2","gemini-v1","gemini-v2")
        job = sweep.create(("smoke",),methods=methods,spawn=False)
        initial = sweep.snapshot(job)
        first = next(t for t in initial["tasks"] if t["method"]=="openai-v1")
        sweep.stop_task(job,first["id"])
        sweep.stop_lane(job,"gemini")
        statuses = {t["method"]:t["status"] for t in sweep.snapshot(job)["tasks"]}
        self.assertEqual(statuses["openai-v1"],"cancelled")
        self.assertEqual(statuses["openai-v2"],"queued")
        self.assertEqual(statuses["gemini-v1"],"cancelled")
        self.assertEqual(statuses["gemini-v2"],"cancelled")
        calls=[]
        def runner(tickets, provider, **kwargs):
            calls.append(provider)
            return [fake_result(provider)]
        with patch.object(sweep,"run_evaluation",side_effect=runner), \
             patch.object(sweep,"load_mode_tickets",return_value=([{}],{})), \
             patch.object(sweep,"load_env",return_value={}):
            sweep.run(job)
        self.assertEqual(calls,["openai-v2"])
        self.assertEqual(sweep.snapshot(job)["job"]["status"],"completed")

    def test_whole_stop_cancels_entire_queued_job(self):
        job=sweep.create(("smoke",),methods=("openai-v1","gemini-v1"),spawn=False)
        sweep.stop(job)
        before=sweep.snapshot(job)
        self.assertEqual(before["job"]["status"],"stopping")
        self.assertTrue(all(t["status"]=="cancelled" for t in before["tasks"]))
        with patch.object(sweep,"run_evaluation") as call:
            sweep.run(job)
        call.assert_not_called()
        self.assertEqual(sweep.snapshot(job)["job"]["status"],"cancelled")

    def test_stop_running_task_is_cooperative_and_other_provider_continues(self):
        job=sweep.create(("smoke",),methods=("openai-v1","gemini-v1"),spawn=False)
        seen=[]
        def run_fake(tickets, provider, **kwargs):
            seen.append(provider)
            if provider=="openai-v1":
                task=next(t for t in sweep.snapshot(job)["tasks"] if t["method"]==provider)
                sweep.stop_task(job,task["id"])
                self.assertTrue(kwargs["cancel_requested"]())
                raise EvaluationCancelled("Stop requested")
            return [fake_result(provider)]
        with patch.object(sweep,"run_evaluation",side_effect=run_fake), \
             patch.object(sweep,"load_mode_tickets",return_value=([{}],{})), \
             patch.object(sweep,"load_env",return_value={}):
            sweep.run(job)
        statuses={t["method"]:t["status"] for t in sweep.snapshot(job)["tasks"]}
        self.assertEqual(statuses,{"openai-v1":"cancelled","gemini-v1":"completed"})
        self.assertEqual(set(seen),{"openai-v1","gemini-v1"})


if __name__ == "__main__":
    unittest.main()
