"""Adaptive, bounded Gemini batch recovery for Evaluation only.

Staged outside the active repository until the current automated sweep ends.
Does not alter OpenAI, local MLX, single-ticket classification, or prompts.
"""
from __future__ import annotations

import math
from dataclasses import replace
from time import monotonic
from backend.evaluation import batching
from backend.evaluation.config import (
    MODEL_LIMITS, RETRY_BUDGET_SECONDS, REQUEST_INTERVAL_SECONDS,
    BATCH_REQUEST_TIMEOUT_SECONDS,
)
from backend.evaluation.provider_limits import RateWindow
from backend.llms.gemini import configured_categories
from backend.llms.retry import LLMError

# An HTTP request may already make three physical attempts inside read_provider_response.
# Subdivision retries are capped independently, preventing unbounded costs.
# Each initial batch may consume at most 30 actual HTTP attempts, including
# transport retries and all adaptive fallback sub-batches.
MAX_SPLIT_DEPTH = 6
MAX_PHYSICAL_ATTEMPTS_PER_BATCH = 30
MAX_BATCH_CALLS_PER_BATCH = 30
TRANSIENT_DELAY_MAX = 20.0
MODEL_COOLDOWN_MAX = 90.0
# Shared across sequential Gemini model tasks in one worker; no disk or API keys.
_COOLDOWN = {}


def model_limits(provider, model, key, configured):
    """Resolve the shared batching policy at call time."""
    return batching.model_limits(provider, model, key, configured)


def _failure_kind(message):
    lowered = str(message).lower()
    if any(s in lowered for s in (
        "quota exhausted", "http 401", "http 403", "http 400",
        "http 404", "http 402", "http 429", "rate-limit reset",
        "retry wait exceeds timeout", "missing api key",
    )):
        return "permanent"
    if any(s in lowered for s in (
        "temporary error (http 5", "http 503", "http 502",
        "http 504", "http 500", "timed out", "connection failed",
    )):
        return "transient"
    if any(s in lowered for s in (
        "invalid", "incomplete", "not completed", "decoded",
        "response exceeds size", "malformed",
    )):
        return "format"
    return "permanent"


def _bounded_config(env):
    interval = float(env.get("EVALUATION_REQUEST_INTERVAL_SECONDS", REQUEST_INTERVAL_SECONDS))
    timeout = float(env.get("EVALUATION_BATCH_TIMEOUT_SECONDS", BATCH_REQUEST_TIMEOUT_SECONDS))
    retry_budget = float(env.get("EVALUATION_RETRY_BUDGET_SECONDS", RETRY_BUDGET_SECONDS))
    if not (math.isfinite(interval) and 0 <= interval <= 600
            and math.isfinite(timeout) and 1 <= timeout <= 120
            and math.isfinite(retry_budget) and timeout <= retry_budget <= 600):
        raise ValueError("Invalid evaluation timing configuration")
    return interval, timeout, retry_budget


def run(tickets, method, env, pause, progress=None, stop_on_error=False,
        request_outcome=None):
    """Classification loop with bounded Gemini-only adaptive batch subdivision.

    Returns tuples in exact source ticket order. Successful recoveries have no
    ticket errors, but report the true aggregate HTTP attempt count. If all
    alternatives fail, the evaluation remains failed (fail-fast unchanged).
    """
    provider = method["provider"]
    model = env.get("GEMINI_MODEL", "")
    if provider != "gemini" or model not in ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite"):
        raise ValueError("Gemini adaptive recovery requires a pinned supported model")
    key = env.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise ValueError("Gemini API key is missing")
    limits = MODEL_LIMITS.get((provider, model))
    if limits is None:
        raise ValueError("Missing Gemini evaluation limits")
    categories = configured_categories(env.get("LLM_CATEGORIES", ""))
    prompt = batching.instructions(provider, method["prompt_version"], categories)
    list(batching.pack(tickets, prompt, limits))
    limits, limits_source, metadata_requests = model_limits(provider, model, key, limits)
    batches = list(batching.pack(tickets, prompt, limits))
    interval, timeout, retry_budget = _bounded_config(env)
    rate_window = RateWindow()

    # Do not subject new work to a burst of calls immediately after a
    # confirmed provider overload in the preceding Gemini test.
    remaining_cooldown = max(0.0, _COOLDOWN.get(model, 0.0) - monotonic())
    if remaining_cooldown:
        pause(min(remaining_cooldown, MODEL_COOLDOWN_MAX))

    results = []
    physical_attempts = 0
    started_root_batches = 0
    network_calls = 0
    adaptive_cap = max(len(x) for x in batches) if batches else 0
    stable_roots = 0

    def emit():
        if progress:
            progress({
                "completed": len(results), "total": len(tickets),
                "batches": len(batches), "requests": physical_attempts,
                "metadata_requests": metadata_requests,
                "limits_source": limits_source + " + adaptive Gemini recovery",
                # Includes both internal HTTP retries and additional split calls.
                "retries": max(0, physical_attempts - started_root_batches),
                "errors": sum(bool(row[3]) for row in results),
            })

    active_root = None

    def on_attempt():
        nonlocal physical_attempts
        # Enforce an exact cost/attempt cap even when the transport internally
        # retries several HTTP requests within one request_batch call.
        if (active_root is not None and
                physical_attempts - active_root["first_attempts"] >=
                MAX_PHYSICAL_ATTEMPTS_PER_BATCH):
            raise LLMError("Adaptive Gemini total-attempt limit reached")
        physical_attempts += 1
        emit()

    def perform(items, tuned_limits):
        nonlocal network_calls
        # A zero-second pause still checks cooperative cancellation in
        # evaluation._run_evaluation's cancellable_pause.
        pause(0)
        if network_calls and interval:
            pause(interval)
        needed = (
            len(prompt.encode())
            + len(batching.encode({"tickets": items}).encode())
            + 640 + len(items) * tuned_limits.answer_tokens_per_ticket
        )
        wait = rate_window.wait_for(needed)
        if wait > retry_budget:
            raise LLMError("Provider rate-limit reset exceeds evaluation wait budget")
        if wait:
            pause(wait)
        network_calls += 1
        return batching.request_batch(
            items, provider=provider, model=model, api_key=key, prompt=prompt,
            categories=categories, limits=tuned_limits, timeout=timeout,
            retry_budget=retry_budget, on_attempt=on_attempt,
            on_headers=rate_window.observe,
        )

    def boosted_limits(current, n):
        # An invalid/truncated response can be output-limited. Raise the
        # allowance only when the model's verified output budget permits.
        desired = min(192, current.answer_tokens_per_ticket * 3 // 2)
        if desired <= current.answer_tokens_per_ticket:
            return None
        if 128 + n * desired > current.output_tokens:
            return None
        return replace(current, answer_tokens_per_ticket=desired)

    def recover(items, depth, counters):
        nonlocal adaptive_cap
        pause(0)
        if counters["calls"] >= MAX_BATCH_CALLS_PER_BATCH:
            raise LLMError("Adaptive Gemini request-call limit reached")
        if physical_attempts - counters["first_attempts"] >= MAX_PHYSICAL_ATTEMPTS_PER_BATCH:
            raise LLMError("Adaptive Gemini total-attempt limit reached")

        counters["calls"] += 1
        try:
            return perform(items, limits)
        except LLMError as error:
            kind = _failure_kind(error)
            if kind == "permanent":
                raise
            last_error = error

        # A malformed moderate-size response can be retried with more output
        # tokens. For near-maximum large batches split instead of overrequesting.
        if kind == "format" and depth == 0 and len(items) <= 180 and not counters.get("boosted"):
            tuned = boosted_limits(limits, len(items))
            if tuned and counters["calls"] < MAX_BATCH_CALLS_PER_BATCH:
                counters["boosted"] = True
                counters["calls"] += 1
                try:
                    return perform(items, tuned)
                except LLMError as error:
                    if _failure_kind(error) == "permanent":
                        raise
                    last_error = error

        if (len(items) <= 1 or depth >= MAX_SPLIT_DEPTH):
            # The smallest possible batch cannot be split further. Only a
            # *transient* provider failure may use the remaining retry budget;
            # invalid responses from a single-ticket request or permanent
            # quota/auth failures are not helped by repeating indefinitely.
            if kind == "transient":
                while (counters["calls"] < MAX_BATCH_CALLS_PER_BATCH and
                       physical_attempts - counters["first_attempts"] <
                       MAX_PHYSICAL_ATTEMPTS_PER_BATCH):
                    pause(min(TRANSIENT_DELAY_MAX, max(interval, 2.0 ** min(depth, 4))))
                    counters["calls"] += 1
                    try:
                        return perform(items, limits)
                    except LLMError as error:
                        if _failure_kind(error) != "transient":
                            raise
                        last_error = error
            raise last_error
        if (counters["calls"] >= MAX_BATCH_CALLS_PER_BATCH or
                physical_attempts - counters["first_attempts"] >=
                MAX_PHYSICAL_ATTEMPTS_PER_BATCH):
            raise last_error

        # Response-format errors almost always improve with fewer entries.
        # Transport overload also receives a cooldown before its first split.
        adaptive_cap = min(adaptive_cap, max(1, len(items) // 2))
        if kind == "transient":
            pause(min(TRANSIENT_DELAY_MAX, max(interval, 2.0 * (2 ** depth))))
        middle = len(items) // 2
        # Never drop/duplicate ticket IDs; concatenate in original order.
        left = recover(items[:middle], depth + 1, counters)
        right = recover(items[middle:], depth + 1, counters)
        return left + right

    emit()
    for number, original in enumerate(batches, 1):
        pause(0)
        started_root_batches += 1
        start_attempts = physical_attempts
        counters = {"calls": 0, "first_attempts": physical_attempts}
        active_root = counters
        # After a large batch fails, proactively apply the learned smaller cap
        # to subsequent batches in THIS evaluation.
        groups = [original[i:i + adaptive_cap]
                  for i in range(0, len(original), adaptive_cap)]
        try:
            answers = []
            for group in groups:
                answers.extend(recover(group, 0, counters))
            if len(answers) != len(original):
                raise LLMError("Adaptive Gemini incomplete batch")
            _COOLDOWN.pop(model, None)
            rows = [(category, confidence, f"gemini:{model}:batch-v1", "")
                    for category, confidence in answers]
            results.extend(rows)
            if request_outcome:
                request_outcome({
                    "number": number, "status": "success",
                    "tickets": len(original),
                    "attempts": physical_attempts - start_attempts,
                })
            # AIMD: grow conservatively only after two clean root successes.
            # Split/retried roots do not count as clean successes.
            if counters["calls"] == 1 and physical_attempts - start_attempts == 1:
                stable_roots += 1
                if stable_roots >= 2 and adaptive_cap < len(original):
                    adaptive_cap = min(limits.max_tickets or len(original),
                                       max(adaptive_cap + 1, int(adaptive_cap * 1.25)))
                    stable_roots = 0
            else:
                stable_roots = 0
        except LLMError as error:
            if _failure_kind(error) == "transient":
                _COOLDOWN[model] = monotonic() + MODEL_COOLDOWN_MAX
            rows = [("FEHLER", 0.0, f"gemini:{model}:batch-v1", str(error))
                    for _ in original]
            results.extend(rows)
            if request_outcome:
                request_outcome({
                    "number": number, "status": "failed",
                    "tickets": len(original), "attempts": physical_attempts - start_attempts,
                    "error": str(error)[:200],
                })
            emit()
            if stop_on_error:
                break
        emit()
    return results
