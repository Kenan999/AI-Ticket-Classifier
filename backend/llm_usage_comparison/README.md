# LLM Usage Comparison

Inspect actual chat activity and linked ticket-classification requests.
Dataset evaluation stays in the separate evaluation feature.

- dashboard.py: combined conversation-history table and record inspection.
- history.py: durable chat event storage and the conversation_history SQL view.
- LLM request details come from Observation and are linked by conversation/ticket ID.
- Storage: results/llm_configuration_results/history.sqlite3.

Classifier prompts, datasets and confidence rules are unchanged.

## History views

All three are SQL views over the same stored records; they do not duplicate data.
The dashboard displays newest events first and provides a request/result/error inspector.

| View | Contents |
| --- | --- |
| Conversation comparison (`conversation_history`) | Chat API events and application/chat LLM observations, including greeting routing, replies and classification. Excludes refresh/session cleanup. |
| Activity (`activity_history`) | Demo reset, conversation end, ticket dismissal and support close events. |
| Complete History (`complete_history`) | Both views above plus structured local runtime errors, in one timeline. Evaluation results remain excluded. |

### Reading a record

- Conversation ID links available ticket/session references; older or standalone errors may have no conversation ID.
- Step identifies the API operation or model stage. Complete History also labels conversation, activity or runtime-error records.
- Provider/model identify LLM calls. Administrative events have no model.
- Request contains the submitted message and recorded payload/settings where available.
- Result contains the saved reply, routing decision, classification or API outcome.
- Error contains recorded failure details. Local runtime errors include stage, model and error type.
- Started/completed timestamps describe the event; duration is elapsed seconds when both exist.
- Blank fields mean unavailable or not applicable, not zero or an inferred result.
- A chat API event and its underlying LLM observation are different layers of the same interaction, not two customer messages. Runtime errors may also appear in the related request's error details; do not count them as additional model calls.
- Optional Observation recording must be enabled to capture LLM payloads. Hard process termination can leave incomplete records; API errors before a valid request is accepted are not guaranteed to create chat events.
- Credentials and customer access tokens are excluded. No classifier prompts, confidence rules or training data are modified by these views.

Evaluation history is stored separately in `results/evaluation/evaluation_history.sqlite3`.

## Model and fine-tuning provenance

New LLM observation requests snapshot model_provenance inside request_json._observation.
It includes the requested model, pinned revision when known, project fine-tuning status
(yes/no/unknown), base model/revision, trained model or adapter version, training run,
training dataset version and training settings. The source is the matching model's
config.json. Current supplied models are declared not additionally trained by this
project; this does not claim they were never trained/tuned by their publishers.
Unknown model overrides retain unknown provenance. Cloud aliases do not establish
an exact immutable provider revision. Existing records are not retroactively filled.
This records configuration declarations; it does not train a model or verify an
adapter was loaded. Restart services after changing configuration.

Die lokale Phasenprojektion kennt zusätzlich `energy_wh`: nur für lokale Modelle, geschätzt als (angenommene Watt × prognostizierte Sekunden/Ticket bei einer Anfrage) / 3.600. Cloud-Modelle geben `None` zurück. Die Leistung wird nicht gemessen; bei mehreren gleichzeitigen Anfragen fehlt eine Verbrauchsmessung.

In der LLM-Configuration-Simulation bedeutet Phase-3-Temperatur **Änderung zur jeweiligen
V3-Referenztemperatur** (0 = gespeicherter V3-Messzustand, alle acht Modelle). Ein
Qwen-spezifischer Sperrschalter wird nicht verwendet. „Zurücksetzen“ lädt die
V3-Standardregler (einschließlich einer gleichzeitigen Anfrage), nicht den besten
Paralleltest; gespeicherte Echtläufe bleiben unverändert. Die geschätzte lokale
Energie steigt im Projektionsmodell mit höherer Temperatur über die angenommene
Laufzeit – das ist **keine empirisch bestätigte Leistungskennlinie**. Für
Cloud-Modelle wird weiterhin keine Energie behauptet.
