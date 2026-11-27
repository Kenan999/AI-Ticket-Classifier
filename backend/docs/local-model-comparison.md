# Why these three additional local LLMs were selected

The three new candidates are **Gemma 3 4B Instruct**, **Phi-4 Mini Instruct**, and **Llama 3.2 3B Instruct**. **Qwen3 4B Instruct remains the original local comparison model; it is not one of the three additions.** All three new model packages have been downloaded for the local Mac preview.

This is a practical shortlist for an M1 Pro Mac with 16 GB of memory, ticket classification, and customer text generation. It is not a claim that these are the world's best or newest models. Selection means they warrant a controlled comparison; it does not mean they have passed every application function or earned a production recommendation.

## Models and individual rationale

| New candidate | Upstream characteristics | Reason to include it |
| --- | --- | --- |
| Gemma 3 4B Instruct | Google; 4B class; multilingual instruction model. This application uses a text-only MLX 4-bit conversion, not its image-input path. | Tests a Google open-weight model near Qwen's size, with broad multilingual coverage and a different model family. |
| Phi-4 Mini Instruct | Microsoft; 3.8B parameters; text input/output; German and English supported; MIT upstream license. | Tests a compact model whose training emphasizes reasoning and instruction following, with a different license and training approach. |
| Llama 3.2 3B Instruct | Meta; 3.21B parameters; text input/output; German and English supported; grouped-query attention. | Provides the smallest candidate here, explicitly intended for dialogue, retrieval and summarization, allowing a size-versus-quality comparison. |

These are publisher descriptions of the upstream models. They do not guarantee the quality, memory use, or speed of the installed quantized conversions. Sources: [Google model card](https://huggingface.co/google/gemma-3-4b-it), [Microsoft model card](https://huggingface.co/microsoft/Phi-4-mini-instruct), and [Meta model card](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct).

Installed conversions: [Gemma text 4-bit package](https://huggingface.co/mlx-community/gemma-3-text-4b-it-4bit), [Phi-4 Mini 4-bit package](https://huggingface.co/mlx-community/Phi-4-mini-instruct-4bit), and [Llama 3.2 3B 4-bit package](https://huggingface.co/mlx-community/Llama-3.2-3B-Instruct-4bit). These are community conversions, distinct from the publisher repositories.

## 25 reasons for the choices

The first thirteen explain the shared shortlist criteria; the remaining twelve explain each model's specific role. These are reasons to evaluate the candidates, not twenty-five claims of proven superiority.

1. **Both required tasks:** each is a generative language model, allowing customer replies as well as ticket labels.
2. **Instruction-ready weights:** their instruction-tuned variants can be evaluated without creating a new fine-tuning or training project.
3. **Relevant model size:** roughly 3–4B parameters is a sensible class to investigate on this 16 GB Mac; peak application memory still needs measurement.
4. **Reduced weight storage:** four-bit conversions lower the weight-memory requirement compared with higher precision, accepting a quality tradeoff that must be measured.
5. **Apple-silicon runtime:** MLX provides an execution path suited to this Mac's hardware.
6. **Available conversions:** all three already have downloadable MLX packages, so custom conversion work is not a prerequisite.
7. **Shared application interface:** the existing chat-completions adapter can connect all three to classification and generation without separate customer workflows.
8. **Local generation:** once installed, generation can run without a cloud-generation API connection. This does not assert that every other application component is offline.
9. **No provider charge per local request:** local inference allows repeated experiments without per-request generation API fees; hardware, electricity and maintenance still cost money.
10. **Unchanged classification comparison:** all can receive the existing classification prompt and category definitions, so no candidate needs a custom prompt advantage.
11. **Shared retrieval evidence:** the same local embeddings and retrieved policy passages can be supplied to each, reducing retrieval differences as a source of comparison bias.
12. **Reproducibility:** pinned model revisions make the installed weights identifiable across reruns.
13. **Model-family diversity:** three additional families help test whether behavior depends on Qwen specifically; they broaden comparison without introducing new product features.
14. **Gemma's multilingual coverage:** Google's published coverage of more than 140 languages motivates testing multilingual customer text. It does not establish German accuracy in this application.
15. **Gemma's comparison role:** it adds a local Google model alongside the existing Gemini comparison; Gemma and Gemini remain different models, not equivalent local and cloud editions.
16. **Gemma's capacity comparison:** its 4B class is close to the original Qwen 4B model, making a roughly similar-size family comparison possible.
17. **Gemma's text-only conversion:** the selected package keeps this experiment focused on ticket and chat text rather than expanding into image features.
18. **Phi's license distinction:** the upstream MIT license provides a clearly documented licensing alternative to the Gemma and Llama terms.
19. **Phi's training emphasis:** Microsoft's emphasis on reasoning-dense training makes it a useful hypothesis to test on ambiguous customer requests, not a guarantee of better decisions.
20. **Phi's supported languages:** English and German are explicitly listed, matching languages relevant to this project.
21. **Phi's instruction training:** its published supervised and preference training motivates measuring instruction adherence, structured output and concise responses.
22. **Llama's smaller size:** at 3.21B parameters, it supplies the smallest candidate here for testing latency and memory against answer quality.
23. **Llama's stated use cases:** dialogue, knowledge retrieval and summarization align with customer support and document-grounded answers.
24. **Llama's explicit German support:** German is among its officially supported languages, making it a relevant candidate for the project's bilingual checks.
25. **Llama's cache architecture:** grouped-query attention is relevant to inference efficiency and conversation-cache costs; actual savings on this Mac remain a measurement question.

Model-specific facts in reasons 14–17 come from the [Google card](https://huggingface.co/google/gemma-3-4b-it) and the linked conversion; reasons 18–21 from the [Microsoft card](https://huggingface.co/microsoft/Phi-4-mini-instruct); reasons 22–25 from the [Meta card](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct). Runtime and comparison criteria describe this project's design, not manufacturer benchmark claims.

## Initial measurements (retained as historical evidence)

Evidence: `results/model-parity-report.json`, produced by `results/model-parity-probe.py` on the Mac. This was five sequential checks per new model: two individual classifications, one customer-chat service call with local policy retrieval, one short German generation request, and one two-ticket batch.

| Check | Gemma | Phi | Llama |
| --- | ---: | ---: | ---: |
| Invoice classification, first request after model selection | 13.45 s | 3.88 s | 2.73 s |
| Account classification, subsequent request | 2.71 s | 1.35 s | 1.19 s |
| Customer chat with policy retrieval | 4.98 s | 9.69 s | 3.72 s |
| Short German generation | 2.28 s | 0.70 s | 0.71 s |
| Two-ticket evaluation batch | 3.81 s | 5.68 s | 1.60 s |

All fifteen checks returned output. The two individual classifications and two batch items per model returned the expected Invoice and Account categories. These are tiny smoke checks, not a full validation-set accuracy result. Reported confidence values are model outputs, not calibrated probabilities or measured accuracy.

The first-request figures include model loading or switching effects and are not clean cold-start benchmarks. Each row has only one observation; generated lengths differ, especially for the policy response. The table cannot establish stable latency, throughput, memory use, or a universal winner.

Response quality was mixed. Gemma asked a follow-up country question for the policy request and added unrequested English explanation to the German sentence. Phi produced a much longer policy response whose details require source checking. Llama produced a shorter policy summary. Returning output therefore does not establish groundedness, completeness, instruction compliance, or equal quality.

## Current integration and evidence

All six choices are exposed in the local Mac preview: GPT-4.1 mini, Gemini 3.5 Flash-Lite, the original Qwen and the three new local candidates. Installation and selection do not guarantee reliable responses. The selected local model is shared across local inference paths, while the ticket-classifier provider and customer-chat provider remain independently selectable. Evaluation has independent per-model/per-prompt methods and result files; Observation preserves actual model names and recorded failures.

The expanded verification covers the complete automated suite, actual HTTP integration, Chromium and WebKit behavior, all six providers in Observation, live chat/RAG probes, and the unchanged 45-ticket evaluation sample for V1/V2/V3. The consolidated [verification report](local-verification.md) gives exact completed counts, failures, accuracy and remaining limits. These larger checks supersede the initial five-call smoke probes above as the current integration evidence.

The initial HTTP embedding failures remain in their historical report. After repairing the local embedding path and optional JSON-fence parsing, the new complete application probe passed 46 of 48 functional checks. Llama failed strict JSON output in the greeting and RAG classification paths. Five models passed all eight tested functional checks; that is not a factual-quality or final-dataset accuracy claim.

Independent review found unsupported shipment assertions in Qwen and Llama, an unimplemented future-update promise in Llama, missing policy citations across the local models, geographic-scope omissions, and an internal record ID in Phi's first order answer. Those are recorded limitations, not corrected evaluation outputs. No model is presented as universally best.

The completed 45-ticket batch comparison produced these correct counts without changing the dataset or prompt versions:

| Local model | V1 correct /45 | V2 correct /45 | V3 correct /45 |
| --- | ---: | ---: | ---: |
| Original Qwen3 4B | 35 | 44 | 43 |
| New Gemma 3 4B | 39 | 44 | 44 |
| New Phi-4 Mini | 37 | 36 | 35 |
| New Llama 3.2 3B | 32 | 34 | 30 |

Gemma has the strongest counts among the three additions on this small sample. Phi required 60 requests for V1 and 86 for V2, taking 225.5 and 272.8 seconds for the full 45-ticket batches, including split retries. A captured replay reproduced Phi returning a top-level JSON array instead of the required object; it finished normally, and the existing split retry recovered both singleton requests. This identifies the replayed failure, not every earlier attempt. These batch durations are not per-ticket interactive timings. The [completed evaluation report](../../results/verification-evaluation/20261124T100905Z/report.md) retains all 36 runs and the diagnostic evidence.

A later retry of the customer's existing order question through the actual Safari staff Retry action still failed with the selected Llama model: it returned a two-category array plus prose and reached the 128-token output limit. The separate OpenAI customer reply had succeeded. The ticket now retains a visible classification failure and Retry action, with no invented category or confidence and no forced provider fallback. The selected provider, saved customer text, classifier instructions and output limit were preserved. See [last-conversation evidence](../../results/verification-last-conversation.json). This is an unresolved model-output limitation, not a greeting-routing failure.


The local runtime caps prompt plus generation at 8,192 tokens and processes one generation request at a time. Publisher context-window specifications do not override those operational limits. This verifies the application's text path, not image input, arbitrary tool calling, concurrent serving or production readiness.

The complete validation and final evaluation corpora have not been run for every model. Smoke measurements, deterministic application tests and browser checks serve different purposes and must not be combined into a claim of perfect accuracy. The existing single-classification, batch and RAG paths already use distinct instruction wrappers; those distinctions were retained.

Qwen remains the original baseline. The three additions belong to the local experimental comparison and have not been promoted to the Linux server. Classifier prompt versions, training data and the configured review threshold remain unchanged. The new conversational instructions are separately documented in [conversation-layer-prompts.md](conversation-layer-prompts.md).
