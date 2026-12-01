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

## 8. Projektkommunikation und aktueller Entwurfsstand (1. Dezember 2026)

- **Verbindliche Formulierung für externe Projektkommunikation:** IHK-Bericht, Präsentation und Nachrichten an das Team sollen geräteunabhängig bleiben. Keine konkreten Rechner-, Hardwaremodell- oder Spezifikationsangaben; stattdessen von "lokaler Modellausführung", "lokaler Inferenzumgebung" bzw. "lokalem Fallback" sprechen. Entwicklungsumgebungen und lokale Pfade sind interne Wartungsinformationen und nicht Teil der fachlichen Projektbeschreibung.
- Das gemeinsame Google-Dokument, Kapitel 2.4, und die separate Berichtskopie wurden am 01.12. auf konkrete Gerätenennungen geprüft: keine gefunden. Beide Google-Dokumente wurden nicht verändert.
- Der noch **nicht gesendete** Entwurf in Discord `IHK GenAI / #Allgemein` wurde am 01.12. überarbeitet: gerätespezifische Hardwareangabe entfernt, nachvollziehbare Evaluations- und Operationaltest-Werte beibehalten, den tatsächlich beobachteten lokalen Qwen→GPT-4.1-Fallback ergänzt, lokale Cloud-Testblockierung klar von einem realen Provider-Ausfall abgegrenzt, fehlenden vollständigen Drei-Provider-Live-Nachweis betont. Der Entwurf bleibt ungesendet bis zum ausdrücklichen Auftrag.
- Die offizielle Dokumentation sollte aus den gemessenen Daten keine generalisierte Aussage über eine bestimmte Hardwareplattform ableiten. Die konkrete Hardwareausstattung ist nicht Teil des Geschäftsproblems oder der Modellstrategie.

## 9. Live-Paralleltest in LLM Configuration (1. Dezember 2026)

Die vorherige Arbeitspause wurde vom Benutzer durch den neuen Entwicklungsauftrag aufgehoben. Die Phasenprojektion und die Klassifikations-Fallback-Priorität blieben unverändert.

- UI: AI Operations → LLM Configuration → „Echter Paralleltest · 2 oder 3 Tickets“. Die Sidebar-Auswahl „Gleichzeitige Anfragen“ steuert die Anzahl; bei 1 ist der Startbutton deaktiviert. Erst der ausdrückliche Start löst reale, parallele Klassifikationsanfragen mit den gespeicherten Modellparametern aus. Tickettexte werden nicht in den Ergebnisdatenbanken gespeichert.
- Die bestehenden Benchmark-Funktionen starten 2–3 Aufrufe über eine gemeinsame Barrier synchron, messen Laufzeiten und Fehler und speichern Ergebnisse. Paralleltest-Antworten werden zusätzlich in Observation unter einer gemeinsamen Lauf-Kennung gespeichert. Tokenzahlen stammen aus den Providerantworten, während API-Kosten daraus mit hinterlegten Preisen geschätzt werden.
- Observation: Eigene Stage „Paralleltest (LLM Configuration)“ und eigene Symbole mit zwei oder drei parallelen Pfeilen. Kein Fallback-Loop; die Fallback-Logik und -Symbole wurden nicht verändert. Jeder Einzelaufruf bleibt mit Status, gemessener Dauer und Kostenangabe sichtbar.
- Verifizierte Live-Tests mit synthetischen Tickets am 01.12.2026: 2 parallel → 2/2 erfolgreich, 1,05 Sekunden Gesamtdauer, Lauf 8cfe09609b6142d3bdadb33c611ebea2; 3 parallel → 3/3 erfolgreich, 1,13 Sekunden Gesamtdauer, Lauf c4de86073a3c4c91ade9ebb23931764c. Im gemeinsamen Observation-Speicher sind insgesamt fünf erfolgreiche Einträge mit Provider-Tokenzahlen sichtbar. API-Kostenschätzung: rund 0,000398 USD bzw. 0,000599 USD; keine abgerechneten Beträge.
- Streamlit-Oberfläche wurde in der Observation-Ansicht geprüft: Beide Gruppen haben die richtigen Parallel-Icons, der Dreierlauf zeigt drei einzeln aufklappbare erfolgreiche Anfragen. 21 relevante Regressionstests zunächst bestanden; umfangreichere Prüfung steht noch aus. Stichprobenwerte nicht als allgemeine Performancegarantie ausgeben.
- Code und diese ergänzte Notiz befinden sich lokal im Branch main und wurden bislang weder committed noch gepusht.

## 10. Ergebnisse gesichert, bestes Testprofil wiederhergestellt und Steuerung vereinheitlicht (01.12.2026)

- **Ergebnisse vor der UI-Änderung gesichert.** Zwei SQLite-Datenbanken wurden mit der SQLite-Backup-API konsistent unter `results/llm_configuration_results/backups/parallel-results-20261201T031549Z/` kopiert. Beide Backups haben `PRAGMA integrity_check = ok`. `manifest.json` enthält Hashes und nur Metadaten der protokollierten Testläufe. Alles liegt unter dem Git-ignorierten `results/`, weder Veröffentlichung noch Veränderung bestehender Messungen.
- **Originalwerte erhalten:** Zwei echte Paralleltestläufe in `concurrency_benchmarks.sqlite3`: zwei Tickets 2/2 erfolgreich bei 1,0523 s, drei Tickets 3/3 bei 1,1325 s. Die fünf zugehörigen Observation-Einträge wurden nach den UI-Änderungen erneut kontrolliert. Es gab keine neuen Modellaufrufe.
- **Bester bisher gespeicherter Paralleltest:** aus den vollständig erfolgreichen gespeicherten Läufen nach gemessenem Durchsatz (`erfolgreiche Anfragen / Gesamtdauer`) ermittelt. Von den zwei aktuellen Läufen ist es Gemini 3.5 Flash-Lite mit drei gleichzeitigen Tickets, 3/3 Erfolgen, 1,1325 s Gesamtdauer (etwa 2,65 Tickets/s). Dieser Vergleich aus zwei Mini-Stichproben ist **keine** globale Optimierung und keine Evaluation der Klassifikationsgenauigkeit.
- **Zurücksetzen:** Der Button in `LLM Configuration` lädt die belegte V3-Referenz für die Phasenprojektion (Temperatur 0,0, maximale Token 256, Wiederholungen 2, Qwen-Sonderregel aktiv), setzt den Energieannahmewert auf 30 W und wählt, falls das Modell noch verfügbar ist, das am besten dokumentierte vollständig erfolgreiche Paralleltestprofil (derzeit Gemini, Parallelität 3). Wenn keine geeignete Messung vorliegt, gilt der Referenzwert Parallelität 1. **Keine** echten Inferenzparameter, gespeicherten Beobachtungen, Modellprioritäten oder Produktivdienste werden dabei verändert. 30 W bleibt ausdrücklich eine Annahme.
- **Bedienoberfläche:** Der komplette echte Paralleltest inklusive Modellwahl, zwei/drei Testticketfeldern, Auslöser sowie letzten und besten gespeicherten Ergebnissen wurde in die linke Seitenleiste unter „Echte Tests“ verlagert. Im Hauptbereich stehen nur noch die Phasen-/Vergleichsdiagramme. Die Seitenleiste wird beim Seitenstart aufgeklappt.
- **Prüfung:** 18/18 relevante automatisierte Tests bestanden, darunter neue Tests zum Ausschluss fehlerhafter Läufe aus der Bestwert-Auswahl. Die bereits geöffnete Dashboard-Ansicht wurde neu geladen; dort wurde der Button „Zurücksetzen“ tatsächlich betätigt und die Meldung „Gespeicherten Bestwert geladen“ samt drei Tickets überprüft. Im ausgeklappten Testfeld wurden die letzten und besten Ergebnisse korrekt angezeigt. Keine API-Anfrage ausgelöst.
- **Änderungsstand:** Nur lokaler Quelltext/Tests und diese Projektnotiz geändert; weiterhin keine Commits, Pushes, Merges oder Veröffentlichung der Änderungen. Separate Worktrees und laufende Produktivumgebungen unberührt.

## 11. Parallelkoordinaten: Hover-Hervorhebung (01.12.2026)

- Im Dashboard **LLM Configuration → Parallelkoordinaten** hebt das Überfahren einer einzelnen Linie deren Modell/Phase farbkräftig hervor. Alle anderen Linien haben währenddessen **20 % Deckkraft** (80 % verblasst). Dies umfasst sowohl Plotlys WebGL-Linien als auch die zusätzlichen gestrichelten Cloud-Pfade über nicht verfügbare Energiewerte.
- Der Hover über einen Modellnamen auf der ersten Achse hebt die **drei Phasen dieses Modells** hervor. Bei Verlassen oder Wechsel des Diagramms wird die ursprüngliche Deckkraft wiederhergestellt. Die Auswahl ändert keine Prognose, Messdaten, Modellparameter oder gespeicherten Tests.
- Implementierung in `backend/ui/phase_load_component.html`: Abstand zur nächstgelegenen sichtbaren Linie statt verdeckender SVG-Hitboxen. Die aktuelle Achsenfilterung/Brush-Bedienung bleibt erhalten. Die Ergänzung wird durch einen UI-Regressionstest in `backend/tests/test_phase_energy_projection.py` abgedeckt.
- Browserprüfung: direkte Mausbewegungen auf einen Modellnamen, eine Cloud-Linie und eine lokale Linie bestätigten das Hervorheben und anschließende Rücksetzen; keine JavaScript-Fehler. **19/19** relevante Python-Regressionstests bestanden. Kein Provideraufruf durch diese Änderung.

## 12. Aktualisierte Antwort für Christina – nur Entwurf, nicht senden

Die folgende englische Antwort ersetzt den älteren Entwurf im Appendix. Sie ist absichtlich geräteunabhängig. **Nicht verschickt; Änderungen an der Discord-Eingabe und am gemeinsamen Google-Dokument sind nicht Bestandteil dieser Notiz.**

> Hi Christina, thanks for reviewing and integrating 2.3 and my conclusion. I checked section 2.4 against our recorded results and separated what was measured from what was only estimated.
>
> • Evaluation (V3, 1,800 labeled tickets per model): Gemini 3.5 Flash-Lite 1,800/1,800 (100%); GPT-4.1 1,718/1,800 (95.44%); Qwen3-4B 1,698/1,800 (94.33%). Classification accuracy is the reason for the recommended order Gemini → GPT-4.1 → local Qwen.
>
> • Operational tests are separate from Evaluation. With small synthetic test sets at concurrency 1/2/3, Gemini and GPT-4.1 each passed 6/6 calls, Qwen 5/6 (one HTTP 503). Two further real Gemini parallel runs on Dec 1 succeeded: 2/2 tickets in 1.05 s and 3/3 in 1.13 s. The sample is too small to claim optimal performance. Observation records the requests, durations, errors and separate parallel-test markers.
>
> • Priority-based fallback is implemented. A real local Qwen → GPT-4.1 recovery was confirmed in Observation. Simulated cloud-model blocks are explicitly labeled as tests, not genuine cloud outages; a full live failover across all three providers has not yet been verified.
>
> • API costs are estimates based on recorded token usage and configured rates, not invoices. Local electricity consumption and higher-load/phase scenarios are projections, not power or throughput measurements. The parallel-coordinate hover highlight is only a UI improvement; it changes no measured results.
>
> • One correction for section 2.6: GPT-4.1 V3 had 82 DELIVERY→ORDER errors, not 79. I have not edited the shared Google Doc. Please let me know if these clarifications address your comments on 2.4. Thanks!

## 13. Drei-Modell-Fallback bestätigt und lokale Feature-Branches (01.12.2026)

- **Gemessene Fallunterscheidung:** Die echte Unterbrechung einer lokalen Qwen-Verbindung mit erfolgreichem Wechsel zu GPT-4.1 ist unter `run_id=add7748971c446d6a81bf47164cb50fc` belegt. Dagegen simuliert die Stop-Funktion bei Cloud-Modellen lediglich eine lokale Sperre vor dem Netzwerkaufruf; sie belegt keinen echten Ausfall eines Cloud-Anbieters.
- **Test Gemini → GPT-4.1:** Gemini wurde innerhalb der Anwendung gesperrt und GPT-4.1 blieb verbunden. `run_id=a94a9c1c88a34295842bd805cacb2007`, Ticket `T-2A3EF25FC860`: zwei aufeinanderfolgende Observation-Einträge, Gemini `ModelStoppedForTest` (`test_blocked=true`, `network_attempted=false`), danach erfolgreiche echte GPT-4.1-Anfrage, Kategorie CONTACT, Gesamtzeit rund 1,43 s.
- **Test Gemini → GPT-4.1 → Qwen:** Beide Cloud-Modelle wurden gezielt nur innerhalb der Anwendung gesperrt; Qwen blieb verbunden. `run_id=e1d833b797cb4a2ba9abd6c767ab295a`, Ticket `T-8FBBA8E80710`: drei geordnete Observation-Einträge, zwei lokale Test-Sperren ohne API-Aufruf, danach erfolgreiche lokale Qwen-Klassifikation in Kategorie PAYMENT, Gesamtdauer rund 6,11 s. Der komplette **Prioritätenwechsel unter kontrollierter Simulation** ist damit nachgewiesen, jedoch **nicht** ein tatsächlicher zeitgleicher Ausfall beider Cloud-Anbieter.
- **Wiederherstellung geprüft:** Alle drei Modelle sind anschließend wieder als `connected` gemeldet; die aktive gespeicherte Priorität ist Gemini 3.5 Flash-Lite → GPT-4.1 → Qwen3-4B. Für diese Prüfung wurden keine weiteren Modellanfragen ausgelöst.
- **Schriftliche Arbeit:** Ausschließlich die persönliche Google-Docs-Kopie wurde aktualisiert: Abschnitt 2.4 mit präzisen V3-Evaluationsergebnissen und dem abgegrenzten Fallback-Nachweis; in Abschnitt 2.6 wurde die DELIVERY→ORDER-Verwechslung bei GPT-4.1 von 79 auf 82 korrigiert. Das gemeinsame Google-Dokument blieb unverändert.
- **Kommunikation:** Der vorhandene Discord-Entwurf im Linux-Browser wurde aktualisiert, darunter der neue dreistufige Test und die Unterscheidung zwischen echten und simulierten Ausfällen. **Nicht abgesendet.** Keine Veröffentlichung oder Git-Push.
- **Git-Zuordnung:** Die bestehenden Commits `e07ba40` (kontrollierte Fallback-Tests und Observation) und `de13bd4` (Projekthandoff) liegen auf `feature/classification-fallback-observation-20261201`. `a1f205e` (Paralleltests, Observation-Anbindung, Diagramm-Hover, Sidebar/Bestwert) liegt auf dem darauf aufbauenden `feature/llm-configuration-parallel-tests-20261201`. `main` ist lokal wieder auf dem unveränderten Stand von `origin/main` (`4fb52bc`). Der zweite Feature-Branch enthält die ersten beiden Commits über seine Git-Abstammung (gestapelter Branch), nicht als duplizierte Änderungen.
- **Regression:** 32 gezielte Python-Tests für lokale Modellsteuerung, Observation/Fallback, Paralleltest und Energie-/Phase-Darstellung bestanden vor der Branch-Aufteilung. Andere Worktrees mit eigenen uncommitteten Änderungen blieben unberührt.
