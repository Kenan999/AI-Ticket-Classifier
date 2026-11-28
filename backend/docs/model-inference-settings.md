# Per-model inference settings

Configuration uses the existing top navigation and a left-side model picker like Evaluation. The selected model fills the main content area with native Streamlit controls matching Observation. Inspection never switches the active inference model; the local-model activation button is explicit. Each registered model owns an `inference` object in its existing config.json. Empty objects preserve request-specific defaults: classification/routing use 256 output tokens, chat 512; temperature remains 0 for classification/routing, 0.2 for cloud chat and 0 for local chat. Reset an override by unchecking it and saving. Fine-tuning provenance is read-only and separate.

Overrides apply to classification (including evaluation), conversation routing, customer chat and standalone Gemini RAG answering. Unknown environment-selected model names receive no registered model overrides. The exact outgoing payload is recorded; `_observation.requested_inference` snapshots the requested parameters before history transport capture. Local omitted defaults are resolved from the model runtime definition. These are requested settings, not a guarantee that a cloud provider honored them.

## Evidence checked 2026-11-24

- OpenAI GPT-4.1 mini: https://developers.openai.com/api/docs/models/gpt-4.1-mini and https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create . Exposed: temperature, output limit, top_p, frequency/presence penalties. top_k/min_p unsupported by this API adapter. Application output cap: 32768.
- Gemini 3.5 Flash-Lite: https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite and https://ai.google.dev/api/generate-content . Exposed: temperature, maxOutputTokens, topP, frequency/presence penalties. topK remains unknown for this exact configured model and is disabled; min_p has no GenerationConfig mapping. Application output cap: 32768 (below the documented 65536 model limit).
- Local Qwen3 4B, Gemma3 4B, Phi4 mini and Llama3.2 3B: installed `results/local_ai_venv/lib/python3.14/site-packages/mlx_lm/sample_utils.py`, `make_sampler` supports temp, top_p, min_p and top_k; source: https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/sample_utils.py . The custom loopback runtime now forwards these sampler controls. Each model retains its 4096 output cap and 8192 combined prompt/output operational budget. The custom MLX runtime additionally supports **repetition_penalty** (multiplicative, 0.1–2; 1 disables), caller-specified **seed** (integer 0–4294967295), and up to four literal **stop** strings (1–128 characters each), in addition to temperature/top-p/top-k/min-p. Repetition uses MLX make_logits_processors, a specified seed is set before its request, and generation halts at the first matching stop string. The runtime serializes inference. Greedy temperature 0 ignores sampler filters but does not disable repetition penalty. A seed does not guarantee identical output across model revisions or library/hardware versions. An omitted seed is recorded as unknown, not the Evaluation sample seed 42.

Supported means implemented in this application's adapter/runtime with documented parameter support. Unsupported means no supported mapping in this adapter, not a statement about every possible serving stack. Unknown parameters are read-only. Advanced provider features (thinking/reasoning, tools, grammar-constrained decoding, adapters, training settings) remain outside this editor. **Local JSON mode:** a caller can explicitly send response_format with type json_object to request post-generation validation. The runtime rejects output that is not a valid JSON object, but it does **not** implement grammar-constrained decoding or guarantee valid model output. Existing classification callers preserve their own output validation and prompts. Saving does not call providers, download models or train. Cloud defaults and mandatory JSON formatting remain in their existing request builders.

Validation: `python -m unittest backend.tests.test_inference_settings` uses temporary model configs only. Integration/regression tests must set OBSERVATION_DB_PATH and EVALUATION_DB_PATH to temporary paths; never populate the real user history with test requests.


## Finding 3 — history recording and offline regression

Requested local settings are snapshotted from the exact outgoing payload in
`observations.request_json._observation.requested_inference`, including
repetition penalty, seed, stop strings, temperature, token budget and sampler
filters. Omitted values are explicitly defaulted or unknown.
The local runtime response includes `_inference` with **effective
settings**, matched stop string, and the actual JSON validation mode.
Observation metrics propagate that metadata to
`observations.response_json._observation.effective_inference`
for both traced requests and direct chat callers with a nested
`provider_response` object. Existing history rows are not rewritten.

Regression command:
`python -m unittest backend.tests.test_local_inference_history_controls backend.tests.test_inference_settings`.
Tests use mocked generation and temporary SQLite paths. The MLX
runtime process must restart before live requests use the updated code.
