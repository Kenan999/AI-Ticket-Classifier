# Local application verification — 24 November 2026

Status: verification evidence complete.

The local Mac preview runs from /Users/kenanali/Documents/GitHub/AI-Ticket-Classifier-Local-Comparison on branch codex/local-model-comparison. These changes have not been committed, pushed, or deployed to the Linux server.

## Changes verified

- All four installed local models are selectable across classification, customer chat, Evaluation and Observation, alongside the two cloud providers. Evaluation pins its model so changing the interactive selection cannot mix saved results.
- Evaluation files, tables and summary cards keep prompt versions and local models separate. Old incompatible records are not relabelled as a new run.
- Observation records the actual model, source, duration, usage when supplied, estimated cost when configured, retries and failures. Chat and evaluation icons occupy the intended table area. Direct CLI evaluation now records its own grouped run.
- Local RAG responses accept a complete optional JSON fence while preserving strict category/confidence validation. Malformed output returns a safe error rather than a fabricated decision.
- Customer chat preserves the welcome and ticket ID, keeps internal category/confidence/status on the staff dashboard, separates greetings from support retrieval, and supports end-conversation feedback. Ticket counts and human-chat request counts remain independent.
- Failed chat classification is persisted separately from a human-chat request. Staff see Classification failed with Retry; retry uses the saved customer issue, selected classifier and current threshold. A successful customer reply cannot hide a failed classifier.
- Evaluation emits progress during recursive batch retries and preserves failed-response diagnostics, including usage and finish reason when available. No inference settings or retry strategy were changed.
- The local read-only fictional customer fixture contains one Logitech H390 Headset order, ORD-1001, with recorded status processing. No tracking, invoice, payment, refund or carrier-location facts were invented in the database.

## Automated and browser coverage

| Verification | Result | Boundary |
|---|---|---|
| Entire Python test suite | 185 passed, no failures/errors/skips | All 26 collected test modules; model transport mocked; no shared-data writes |
| Main backend HTTP smoke | Passed | Real temporary server; classification, review, persistence, validation; mocked model |
| Customer browser behavior | 16/16 in Chromium and 16/16 in WebKit | Actual frontend, intercepted APIs; no user Safari session mutation |
| Classification failure/retry | Seven scenario groups passed in Chromium and WebKit | Exact greeting-to-order-question flow; unavailable/invalid responses, saved text, selected provider, threshold and duplicate prevention |
| Observation rendering | 15/15 | Actual Streamlit UI with isolated records for all six models |
| Evaluation selector/render combinations | 108 checked | Six models × three prompts × three dataset modes × single/batch |
| Local services after reload | All healthy | Frontend, backend, chat, AI Operations, Observation; all provider connections reachable |

Customer-chat HTTP integration: 16/16 scenarios passed, including temporary SQLite persistence, support handoff and feedback. Detailed evidence is linked below.

## Real application calls

Each model received the same invoice classification, RAG question, greeting, mixed greeting/question, order question, follow-up order-number question and shipping-policy question. Ticket persistence was checked independently. Calls used isolated case, chat and Observation databases; no test tickets were added to the preview.

| Model | Functional checks | Observation identity/completion | Known result |
|---|---:|---|---|
| GPT-4.1 mini | 8/8 | Passed | Tested paths returned and persisted valid responses |
| Gemini 3.5 Flash-Lite | 8/8 | Passed | Tested paths returned and persisted valid responses |
| Qwen3 4B | 8/8 | Passed | Tested paths returned and persisted valid responses |
| Gemma 3 4B | 8/8 | Passed | Tested paths returned and persisted valid responses |
| Phi-4 Mini | 8/8 | Passed | Tested paths returned and persisted valid responses |
| Llama 3.2 3B | 6/8 | Passed | Two strict JSON failures: greeting and RAG classification |

These are functional checks, not a claim that every answer is correct. The first run and failed attempts remain available. The conversational routing/reply instructions were clarified for every model after the first run; the versioned classifier prompts were untouched.

Independent answer review found unsupported shipment assertions in Qwen and Llama, an unsupported future-update promise in Llama, missing policy citations in all four local models, and less precise geographic scope in several local replies. Phi used an internal record ID in its initial order answer, although it recalled the customer order number correctly in the follow-up. The saved cloud replies were grounded for these narrow examples. See the detailed quality review.

## Live classification evaluation

The unchanged smoke sample contains 45 tickets across all nine categories, five per category with the existing seed. Each model/version is measured in batch mode, plus one single-request check. Batch duration is not interactive per-ticket latency.

| Model | V1 correct /45 | V2 correct /45 | V3 correct /45 | Final batch failures |
|---|---:|---:|---:|---:|
| GPT-4.1 mini | 38 | 45 | 45 | 0 |
| Gemini 3.5 Flash-Lite | 42 | 45 | 45 | 0 |
| Qwen3 4B | 35 | 44 | 43 | 0 |
| Gemma 3 4B | 39 | 44 | 44 | 0 |
| Phi-4 Mini | 37 | 36 | 35 | 0 |
| Llama 3.2 3B | 32 | 34 | 30 | 0 |

Completed evaluation runs: 36/36. Planned predictions: 810 batch predictions plus 18 single-request checks. Detailed accuracy, macro-F1, timings, failures, retries and saved-result checks are in the evaluation report.

The complete 180-ticket validation and 1,800-ticket final datasets have not been run against all models. Their application paths and selectors were tested, but the smoke results must not be presented as final-dataset accuracy. Model confidence remains a model output, not a calibrated success probability.

The existing local single-classification adapter appends its own ORDER/DELIVERY guidance; batch evaluation and customer RAG use their existing distinct instructions. This predates this work and was preserved. Do not claim byte-identical prompts between those different application paths.

## Data and scope

- V1/V2/V3 classifier prompts, category rules, training/validation/test files and review threshold were not altered.
- All verification output is separate from user ticket/chat history. The earlier two assistant-created tickets were individually backed up and removed before these isolated checks.
- Observation failures remain visible; no failed result was changed into a pass or moved to another model/version.
- The local runtime serves one generation request at a time with an 8,192-token operational context budget. It is not a concurrent production inference server.
- Safari was inspected and refreshed after confirming the customer chat was empty. The existing order-question ticket was backed up and annotated with its verified failed-classification state; its question and selected provider were preserved. The staff failure card and Retry button were verified in Safari. Full flow checks used isolated Chromium and WebKit sessions.
- Reachability and feature selection do not prove equal model quality. Llama is installed and selectable but is not reliable for every tested function. An actual Safari retry of the existing order question still returned prose plus two categories rather than the required single decision, and was truncated. The staff failure state remains visible; no provider fallback or category was fabricated.

## Evidence

- [Read-only Evaluation and Observation viewer on this Mac](http://127.0.0.1:8520) — isolated snapshots of 279 requests, including 79 failed attempts, across six models and 36 evaluation result files.
- [Full automated suite](../../results/verification-suite/REPORT.md)
- [Initial live application probe](../../results/verification-all-models/features.json)
- [Live application rerun](../../results/verification-all-models-recheck/features.json)
- [Independent response-quality review](../../results/verification-all-models-recheck/quality-review.md)
- [Gemini routing usage/cost recheck](../../results/verification-all-models-recheck/gemini-metrics-recheck.json)
- [Chromium browser report](../../results/verification-ui/report.md)
- [WebKit browser report](../../results/verification-ui/webkit/report.md)
- [Observation UI report](../../results/verification-ui/observation-ui-report.md)
- [Classification retry browser report](../../results/verification-classification-retry/report.md)
- [Classification retry WebKit report](../../results/verification-classification-retry/webkit/report.md)
- [Existing conversation diagnosis and Safari verification](../../results/verification-last-conversation.json)
- [Customer chat HTTP report](../../results/verification-chat-http/report.md)
- [Live evaluation report](../../results/verification-evaluation/20261124T100905Z/report.md)
- [Model choice documentation: 25 reasons](local-model-comparison.md)
- [Exact new conversational instructions](conversation-layer-prompts.md)
