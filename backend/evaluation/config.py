"""Shared evaluation batching policy. No credentials belong here."""
from dataclasses import dataclass

@dataclass(frozen=True)
class ModelLimits:
    context_tokens: int
    output_tokens: int
    max_tickets: int | None = None
    input_budget: int = 16000
    answer_tokens_per_ticket: int = 128
    reserve_tokens: int = 2048

# Official model documentation, checked November 2026:
# https://developers.openai.com/api/docs/models/gpt-4.1-mini
# https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite
MODEL_LIMITS = {
    ("gemini", "gemini-3.5-flash-lite"): ModelLimits(1048576, 65536),
    # Direct V1 API probes passed at 45, 90, 180, 300, 500, 505 and 508 tickets;
    # the 510-ticket response was malformed. Use a 500-ticket operational cap,
    # with enough input budget to form 500-ticket batches for typical test rows.
    # Provider overload (HTTP 503) may still occur at any batch size.
    ("gemini", "gemini-3.1-flash-lite"): ModelLimits(
        1048576, 65536, max_tickets=500, input_budget=40000),

    ("openai", "gpt-4.1-mini"): ModelLimits(1047576, 32768),
    ("openai", "gpt-4.1"): ModelLimits(1047576, 32768),
}

# Evaluation may wait longer than interactive application requests.
RETRY_BUDGET_SECONDS = 300
REQUEST_INTERVAL_SECONDS = 6

# Multi-ticket generation can take longer than an interactive single ticket.
BATCH_REQUEST_TIMEOUT_SECONDS = 60
