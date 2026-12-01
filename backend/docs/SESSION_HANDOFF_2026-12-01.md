# IHK AI Ticket Classifier — Session report and handoff, 2026-12-01

**Purpose:** Retain the investigated evidence, technical decisions, implementation, verified results, feedback and follow-up state from the Nov 30–Dec 1 conversation. This document is a project handoff, not an assertion that every item is deployed or production-ready. **Pause requested by user:** leave runtime, model priority, other worktrees, Discord and Google Docs unchanged until the next explicit instruction.

## 1. Repositories, scope, and current Git state

- **MacBook:** `MacBookPro` (Apple M1 Pro, 16 GB RAM). Primary repository: `/Users/kenanali/Documents/GitHub/AI-Ticket-Classifier`.
- **Branch:** `main`. Feature commit **`e07ba407bca7390392465b80b8d1a78536aec18c`** (`feat: add controlled LLM fallback testing and observation tracking`), authored Dec 1, 2026. Fifteen implementation, UI, test and manual-test-guide files in that commit. Previous base: `4fb52bc`.
- That feature commit was **local only, not pushed** at the time of the session. `origin/main` pointed to `4fb52bc`. The working tree was clean immediately after the feature commit. This handoff is a subsequent documentation-only addition.
- Do **not** copy data between separate worktrees or treat the test data in an integration worktree as tracked data in `main`.
- A separate `AI-Ticket-Classifier-Feature-Evaluation` worktree (branch `feature/evaluation`) has its own uncommitted changes and provides the older AI Operations instance at port **8521**. Leave it intact.

## 2. Kristina's review and documentation work

Kristina's Discord feedback dated **Monday, Nov 30, 2026**:
- **09:03–09:04:** document finalization, questions and readiness to respond.
- **13:04:** chapter 2.3 (NLP Classification) finalized and integrated; process diagram omitted from written thesis, potentially useful for presentation; clarification of Transformer/embeddings, prompt engineering vs. fine-tuning, RAG and prompt-injection discussion.
- **14:13:** **section 2.4 Model Selection & Application** still required evidence-based review. Kristina shortened/edited it in the shared Google Doc, highlighted the edits and attached `Kenan_Feedback_Kapitel_2_4.pdf` (two pages). She asked for grounded decision criteria, real benchmark results vs. estimates, actual Observation functionality, fallback implementation/testing, and precise boundaries between implemented/measured/planned.
- **14:34:** chapter 3 (Conclusion) finalized/integrated.
- **14:41 onward:** she said section 2.4 was the only outstanding document item, shared the Business Case slide and discussed the Daniel meeting. Team coordination and a friendly acknowledgment should accompany the technical reply.

Shared document reviewed in conversation:
`https://docs.google.com/document/d/1WXR-4MBh2PbqAkFcNdomzXs8jR5bzx4wvQiGYJd5KnU/edit?tab=t.0`

Key editorial positions established:
- **Evaluation accuracy is the decisive stated model-selection criterion.** The revised text recommends **Gemini 3.5 Flash-Lite primary → GPT-4.1 cloud fallback → Qwen3-4B local fallback**. Cost, speed, privacy, integration effort and provider independence are additional qualitative operating considerations, **not proven/quantified deciding factors**.
- Do not present the small LLM Configuration checks as evidence that they determined the primary model.
- Keep detailed benchmark/accuracy numbers primarily in section 2.6, with concise decision evidence in 2.4. Avoid repeating chapter 2.7's business discussion.
- **Correction to separately notify the owner of section 2.6:** the actual GPT-4.1 V3 record contains **82 DELIVERY → ORDER errors**, not 79. Accuracy is **1,718/1,800 = 95.44%** (not 96% when rounded to the nearest whole percentage).
- A single **English Discord response draft**, limited to 2,000 characters, had been written and inserted in Discord without sending. It addressed Kristina's Nov 30 messages and PDF with separate measured/calculated/estimated categories. **Do not assume it is still present in the composer**; check before further editing/sending. It predates the later verified *real Qwen-to-GPT fallback* and should be updated to include this evidence.
- **No message was sent to Kristina; no Google Doc edits were made in this conversation.**

## 3. Strict distinction: Evaluation vs. LLM Configuration

These are **independent test procedures, datasets, purposes and measurements**. Never combine their numbers or claim that an operational concurrency test is an Evaluation run.

### A. Dataset Evaluation — classifier correctness

Final **V3**, 1,800 labeled tickets per model, compared with reference categories:

| Model | Correct/total | Accuracy | Macro-F1 (approx.) |
|---|---:|---:|---:|
| Gemini 3.5 Flash-Lite | 1,800/1,800 | 100% | 1.0000 |
| GPT-4.1 | 1,718/1,800 | 95.444% | 0.95245 |
| Qwen3-4B | 1,698/1,800 | 94.333% | 0.94338 |

Source records on Mac `main`:
- `results/evaluation/03_final_gemini_v3_batch_v1.csv` (verified Nov 27 rerun).
- `results/evaluation/sweeps/03f6d9bafd974bf3809ea810737be3c8/final_openai-gpt41-v3_batch.csv`.
- `results/evaluation/sweeps/03f6d9bafd974bf3809ea810737be3c8/final_local-qwen3-v3_batch.csv`.

Interpretation:
- Accuracy and Macro-F1 are **computed from actual recorded classifications**, not forecasts.
- Where API costs appear in Evaluation, they are **estimated from recorded token usage × assumed/configured tariffs**; they are not verified provider invoices.
- Gemini V3 Nov 27 rerun achieved 1,800/1,800. Its recorded estimated total API cost was about **US$0.1096582**; this estimate is **not** an Observation run or an LLM Configuration test.
- This quality comparison is distinct from the small synthetic ticket load measurements below.

### B. LLM Configuration — actual single-ticket operational concurrency

Original **real** operational database:
`/Users/kenanali/Documents/GitHub/AI-Ticket-Classifier-Integration-Local-20261127/results/llm_configuration_results/concurrency_benchmarks.sqlite3`

The `operational_load_runs` table contains **12 rows in 4 runs**, including an additional Qwen run on Nov 28 with changed inference settings. For the **baseline Nov 27** runs, each model received **1 + 2 + 3 = 6 independent synthetic single-ticket calls** (one run each at concurrency 1/2/3), **not** six repetitions at each level, and **not** a 1,800-ticket Evaluation.

| Model | Concurrency 1: success / mean | Concurrency 2: success / mean | Concurrency 3: success / mean | Baseline totals |
|---|---|---|---|---|
| Gemini 3.5 Flash-Lite | 1/1; 0.59036 s | 2/2; 0.56376 s | 3/3; 0.69828 s | 6/6 |
| GPT-4.1 | 1/1; 1.62209 s | 2/2; 0.86420 s | 3/3; 0.81837 s | 6/6 |
| Qwen3-4B on Mac MLX | 1/1; 6.42081 s | 2/2; 3.95094 s | 2/3; 4.34104 s | 5/6; one HTTP 503 |

- Nov 27 baseline: **no recorded timeouts**; the failing Qwen request was an **HTTP 503** at three concurrent requests. Stored `mean_latency_s` is a mean of recorded durations **including the failed call**, and must not be called successful-request-only latency.
- Nov 28 additional Qwen with **changed settings** (`min_p=0.5`, `repetition_penalty=1.1`, `temperature=0.45`, `top_k=373`) recorded 1/1 at 12.27698 s, 2/2 at 3.99846 s, 2/3 at 4.40475 s, also one HTTP 503; **do not merge** this with the Nov 27 baseline.
- Hardware for the tested local Qwen: **MacBook Pro Apple M1 Pro, 16 GB RAM**, MLX runtime.
- The sample size is small and operating conditions differ, so these are indicative operational observations **not a controlled, statistically comprehensive provider benchmark**.
- Implementation: `backend/llm_usage_comparison/concurrency_benchmark.py` with three synthetic ticket texts. Their data are independent of Evaluation and ticket persistence.

### C. Measurements, computations and projections

1. **Observed/measured:** actual ticket predictions and labels in Evaluation; live latency, request outcomes, HTTP errors, and available token usage in Observation/operational tests.
2. **Computed from observed data:** Accuracy and Macro-F1; API **estimated costs** from recorded tokens and **assumed price table**. Token estimates shown for input sizing are not exact provider tokenization unless usage data confirms them.
3. **Estimated/projected, not measured:** future large-scale phase/load results; local energy use based on assumed device power; energy and cost projections. The Desktop `phase-load-analysis` dashboard explicitly states it **runs no real provider load tests** and its phase results are projections. Never pass them off as observed load data.

## 4. Classification fallback — implementation and behavior

Implementations confirmed in `main`:
- `backend/services/classification.py`: iterate the **saved active priority order** when `/classify` does **not** explicitly name a provider; continue after `LLMError`/configured unavailability; return `fallback_used=true` on successful use of a later model. An **explicit provider selection disables automatic fallback**.
- `backend/llms/classification_priority.py` and `backend/llms/classification_selection.py`: separate saved priority and selected model shortlist.
- `backend/api/app.py`: API, saved priority, model connectivity, local runtime control, cloud test-block control and actual classification response.
- `backend/llms/local/runtime.py` plus `backend/llms/local/control.py`: authenticated local-loopback graceful shutdown/restart of the **real** local MLX model process. It does not stop Flask or unrelated services.
- `backend/llms/model_test_control.py`: locally persisted cloud test blocks. **Stop Gemini/GPT-4.1 does NOT stop the Google/OpenAI service.** It prevents Shoply from invoking that cloud model in the classification path. Observation must label this `test_blocked=true`, `network_attempted=false`, **not a genuine provider outage**.
- `backend/llms/connectivity.py`: distinguishes connected, disconnected and `test_stopped` states.
- `frontend/settings/model-settings.js`, `frontend/index.html`, `frontend/styles.css`: Stop/Start actions for active models under **Customer Support Dashboard → LLM Settings → Model connectivity**, confirmation, status refresh and preserving saved priority even when the primary is stopped.
- Actual local stop is separately authenticated; owner-local UI actions are restricted to loopback and allowed origins with explicit request header. **No stop was introduced for production cloud providers.**

**Notably different concepts:**
- Pressing **Stop** does not directly execute an inference fallback. A later *new single-ticket request* must traverse its saved order and encounter the unavailable model. For local Qwen, that is a genuine failed connection. For cloud test blocks, the app records an intentional pre-network block.
- The **document's recommended** Gemini → GPT → Qwen sequence and the **current saved test priority** Qwen → GPT → Gemini are **different**. Preserve this distinction when documenting/model-selection conclusions.
- Do not claim all-three-provider live failover has been tested end-to-end; it **has not**. Backend unit/mock tests established expected behavior and one actual Qwen → GPT path was observed.

## 5. Observation and concrete live evidence

Relevant code:
- `backend/observation/integration.py`, `backend/observation/tracing.py`, `backend/ui/observation.py`.
- One classification's provider attempts are grouped by `run_id`; `fallback_used` and a `fallback_event` annotate the run.
- A successful recovered fallback is displayed as a **loop icon with a small red exclamation mark immediately adjacent, without the word “Fallback”**. The red marker denotes that a fallback occurred; it is **not** a failed overall classification.
- Expanded view shows ordered individual attempts: first **real failed call**, or **locally blocked test call (no API sent)**, then successful fallback model. Summary distinguishes genuine errors from intentionally simulated blocks and should not count recovered classifications as failed runs.
- Safari rendering was adjusted to keep the timestamp, combined loop/warning symbol, duration, model name, and costs aligned in columns; narrow-column wrapping of the word “Fallback” was removed.

**Actual live Qwen → GPT observation, verified from SQLite in `main`:**
- DB: `results/llm_configuration_results/history.sqlite3`.
- Run ID: `add7748971c446d6a81bf47164cb50fc`.
- On **Dec 1, 2026 at 01:28:49 UTC** (02:28:49 Berlin), first `local` `mlx-community/Qwen3-4B-Instruct-2507-4bit` recorded an **error**, then `openai` `gpt-4.1` recorded **success** within the same `run_id`.
- Both rows show `fallback_used=true`; the event records `from_provider=local`, `to_provider=openai`, `result=success`.
- This is **stronger evidence** than solely offline mocks for **that particular real path**; it is not an all-model end-to-end outage test.

## 6. Verification, local services and safety

- Before feature commit, **67 relevant Python tests passed** (selection, priority, provider selection, local runtime control, observation integration/model parity, UI page smoke and concurrency); `node --check frontend/settings/model-settings.js` and `git diff --check` passed. After Safari/Observation tweaks, **43 selected tests passed**. Avoid claiming every possible test or production validation passed.
- Feature implementation committed: **`e07ba40`**. No Git push or production deployment.
- Current development endpoints (localhost, **Mac only**):
  - Shoply frontend: **`http://127.0.0.1:8015`**.
  - Flask classification API: **`http://127.0.0.1:8041`**.
  - New `main` AI Operations/Observation: **`http://127.0.0.1:8525`**.
  - Older, separate `feature/evaluation` AI Operations: **`http://127.0.0.1:8521`**; leave alone.
  - Local MLX Qwen endpoint: **127.0.0.1:18642**, **not listening when last checked** (Qwen was stopped for the manual test).
- **Last verified live state:** saved classification order **active** with **Qwen3 first, GPT-4.1 second, Gemini third**. `/model-status` gave Qwen **disconnected**; GPT and Gemini **connected**. User asked for a pause: **do not restart Qwen or change the order automatically**.
- The main Observation and Flask instances were separated from the `feature/evaluation` worktree to avoid damaging unrelated edits.
- No credentials, secrets or raw private customer ticket contents belong in this handoff.
- Results/SQLite, local selection state and API keys are under the ignored `results/` and private backend settings, **not tracked or pushed**.

## 7. Handoff — next steps only after the user resumes

- **Pause now**. Do not initiate new model requests, alter services, restart Qwen, push code, edit the Google Doc, or send Discord messages without further instruction.
- If user resumes the manual fallback check: confirm saved order and model statuses; send a new **single ticket without an explicit provider**; inspect the recorded `run_id` and the two or more provider traces; restore the stopped model with **Start** only when requested.
- For Kristina: update the unsent **single** English reply to include **real Qwen → GPT-4.1 Observation evidence**, distinguish actual stopped local runtime from locally blocked cloud calls, measured/evaluated/estimated results, and explain that a full 3-provider live failover remains untested. Ask to review the distinct chapter-2.6 error count. **Do not send until explicitly instructed.**
- If Git publishing is requested: check for new changes and push only with user's request; avoid modifying the separate feature worktrees.
- This handoff plus `backend/docs/manual-fallback-check.md` is the reference for resuming. **Reverify changing runtime status at resume; do not assume the paused-process snapshot persists.**

## Appendix — last known unsent Discord reply draft

**Working text only — NOT sent, and NOT updated to include the later real Qwen → GPT-4.1 run.** Preserve as a starting point when the user asks to finalize a single reply. The actual Discord composer state needs separate verification.

> Hi Kristina, thanks for reviewing and integrating 2.3 and my conclusion, and for the Business Case slide. I agree the process diagram belongs in the presentation. Hope you're feeling better! I'm available for questions here.
>
> I checked your feedback PDF against main and the original data. Important distinction for 2.4:
>
> MEASURED / OBSERVED:
>
> • Evaluation (separate from LLM Configuration): 1,800 V3 test tickets per model, compared with ground-truth labels. Gemini 3.5: 1,800/1,800 correct (100%); GPT-4.1: 1,718/1,800 (95.44%); Qwen3-4B: 1,698/1,800 (94.33%). Accuracy and Macro-F1 are calculated from these actual predictions. Classification quality determined our choice of Gemini as primary, then GPT-4.1 and local Qwen as fallbacks.
>
> • LLM Configuration: separate live tests on 27 Nov, with 3 synthetic ticket examples and 1/2/3 concurrent requests (6 calls/model). Gemini 6/6, GPT-4.1 6/6, Qwen 5/6 (one HTTP 503 at concurrency 3). Measured single-request latencies: 0.59s / 1.62s / 6.42s. Qwen ran on M1 Pro Mac, 16 GB. These small samples were NOT used to select Gemini.
>
> • Observation logs actual request durations, errors and token use.
>
> CALCULATED / ESTIMATED:
>
> • API costs are estimates calculated from recorded token use and configured prices, not verified invoices.
>
> • Local energy consumption and future higher-load/phase performance are model-based projections, NOT direct measurements.
>
> • Privacy, vendor dependence and integration effort were qualitative considerations, NOT measured selection criteria.
>
> FALLBACK: priority-based automatic switching is implemented; an offline simulated Gemini failure → GPT-4.1 passed, and manual selection disables fallback. Full 3-provider live failover has NOT been verified end-to-end.
>
> One correction for 2.6: GPT-4.1 V3 had 82 DELIVERY→ORDER errors, not 79 (accuracy 95.44%). I haven't edited the shared document. We can keep detailed evaluation in 2.6 and finalize 2.4 using these verified facts. Thanks!

**Draft update required:** the manual real Qwen-to-GPT success is now verified; describe exactly which part was real vs. blocked locally, and keep the reply under Discord's message-length limit.
