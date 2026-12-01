"""Real two/three-ticket parallel checks with grouped Observation evidence.

This workflow uses provider requests, not the Phase 1–3 projection. Its test
inputs are fictional by default and never written to Observation/history.
"""
from backend.llm_usage_comparison import concurrency_benchmark as benchmark
from backend.observation.database import load_config
from backend.observation import store
from uuid import uuid4


def record_observation(result, config):
    """Persist every completed attempt under a single test-run ID."""
    recording = config.get("recording", {})
    if recording.get("enabled") is not True or "application" not in recording.get("sources", []):
        raise ValueError("Observation recording for application requests is disabled.")
    count = result["concurrency"]
    details = result["details"]
    if count not in (2, 3) or len(details) != count:
        raise ValueError("Observation requires exactly two or three parallel requests.")
    for detail in details:
        slot = detail["ticket_slot"]
        request = {
            "payload": {"model": result["model"], "operation": "parallel_ticket_test"},
            "_observation": {
                "stage": "parallel-test", "run_kind": "parallel",
                "test_origin": "llm-configuration", "test_data": "user-provided-or-synthetic",
                "prompt_version": "V3", "ticket_slot": slot + 1,
                "ticket_count": count, "concurrency": count,
                "network_attempted": detail["error"] != "barrier",
                "requested_settings": result["settings"],
            },
        }
        ident = uuid4().hex
        store.start(config, ident=ident, source="application",
                    provider=result["provider"], model=result["model"],
                    request=request, run_id=result["run_id"],
                    created_at=detail["started_at"])
        timings = {
            "duration_seconds": detail["latency_s"],
            "http_status": detail["http_status"],
            "ticket_slot": slot + 1,
        }
        if detail["success"]:
            response = {**(detail.get("telemetry") or {"classification_valid": True}),
                        "_observation": timings}
            store.finish(config, ident, response, None, detail["completed_at"])
        else:
            error = {"type": "ParallelTicketTestError",
                     "code": detail["error"], "_observation": timings}
            store.finish(config, ident, None, error, detail["completed_at"])
    return count


def run_live_parallel_test(provider, model, tickets, settings=None, *,
                           transport=None, timeout=30, observation_config=None,
                           benchmark_path=None):
    """Run only when explicitly triggered; record real timing and outcomes.

    Optional injected transport/config/path support network-free regression
    testing. A failed request remains a failed observation, not a fallback.
    """
    if not isinstance(tickets, (tuple, list)) or len(tickets) not in (2, 3):
        raise ValueError("Choose exactly two or three tickets.")
    config = load_config() if observation_config is None else observation_config
    recording = config.get("recording", {})
    if recording.get("enabled") is not True or "application" not in recording.get("sources", []):
        raise ValueError("Observation recording must be enabled before the test.")
    if transport is None:
        reason = benchmark.readiness(provider, model)
        if reason:
            raise ValueError(reason)
        transport = benchmark._send_with_usage
    results = benchmark.run_benchmark(
        provider, model, settings or {}, transport=transport,
        timeout=timeout, levels=(len(tickets),), tickets=tickets,
    )
    benchmark.save_benchmark(results, path=benchmark_path)
    record_observation(results[0], config)
    return results[0]
