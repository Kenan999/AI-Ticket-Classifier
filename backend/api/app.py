"""Local JSON API for classification and human review.

Run from the repository root:
    python3 backend/app.py

The API stores cases in SQLite and review feedback in CSV.
It is a local development service, not a public/authenticated deployment.
"""

import os
from pathlib import Path
import threading
import uuid

from flask import Flask, jsonify, request

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.environment_config import apply_project_env
apply_project_env()

from backend.storage import case_storage
from backend.core.categories import dataset_label_for
from backend.core.replies import suggest_customer_reply
from backend.core.review import ReviewError, validate_review
from backend.storage.review_feedback import append_review
from backend.llms.openai.config import openai_api_key
from backend.llms.local_catalog import selected as selected_local_model, resolve_model
from backend.storage.review_settings import get_threshold
from backend.core.review_threshold import requires_human_review
from backend.llms.classification_priority import get_order, save_order
from backend.llms.classification_selection import selected_order
from backend.llms.local import classify_with_local
from backend.llms.openai import classify_with_openai
from backend.llms.gemini import classify_with_gemini
from backend.services.classification import ProviderNotConfigured, ProviderUnavailable, classify_ticket


PROVIDERS = ("openai", "gemini", "local")


def default_provider():
    provider = os.getenv("LLM_PROVIDER", "local").strip().lower()
    return provider if provider in PROVIDERS else "local"


def create_app(review_path=None, case_db_path=None, priority_path=None):
    app = Flask(__name__)
    default_review_path = Path(__file__).resolve().parents[2] / "results" / "reviews.csv"
    app.config["REVIEW_PATH"] = Path(
        review_path if review_path is not None
        else os.getenv("REVIEW_CSV_PATH", str(default_review_path))
    )
    case_db = Path(case_db_path) if case_db_path is not None else app.config["REVIEW_PATH"].parent / "cases.sqlite"
    app.config["CLASSIFICATION_PRIORITY_PATH"] = Path(
        priority_path if priority_path is not None else case_db.parent / "classification_priority.json"
    )
    # Staff classification selection is independent of the shared model catalog.
    app.config["CLASSIFICATION_SELECTION_PATH"] = case_db.parent / "classification_selection.json"
    case_db.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.RLock()

    case_storage.initialize(case_db)

    def load_case(ticket_id):
        return case_storage.load(case_db, ticket_id)

    def store_case(case):
        case_storage.store(case_db, case)

    origins = {
        origin.strip()
        for origin in os.getenv(
            "FRONTEND_ORIGINS",
            "http://localhost:8000,http://127.0.0.1:8000,"
            "http://localhost:5173,http://127.0.0.1:5173,"
            "http://localhost:8015,http://127.0.0.1:8015",
        ).split(",")
        if origin.strip()
    }

    def error(code, message, status=400):
        return jsonify({"error": {"code": code, "message": message}}), status

    @app.after_request
    def cors_for_local_frontend(response):
        origin = request.headers.get("Origin")
        if origin in origins:
            response.headers["Access-Control-Allow-Origin"] = origin
            response.headers["Access-Control-Allow-Headers"] = "Content-Type, X-Local-Runtime-Control"
            response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            response.headers["Vary"] = "Origin"
        return response

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.route("/local-models", methods=["GET", "POST"])
    def local_models():
        from backend.llms.local_catalog import listing, select
        from backend.llms.classification_selection import selected_options
        allowed = {choice["local_model"] for choice in selected_options(
            app.config["CLASSIFICATION_SELECTION_PATH"]) if choice["provider"] == "local"}
        if request.method == "POST":
            body=request.get_json(silent=True)
            if not isinstance(body,dict) or set(body)!={"id"}:
                return error("invalid_model", "Supply one local model ID")
            if body["id"] not in allowed:
                return error("invalid_model", "Local model is not active in this project")
            try:select(body["id"])
            except ValueError as exc:return error("invalid_model",str(exc))
        models = listing()
        models["models"] = [x for x in models["models"] if x["id"] in allowed]
        return jsonify(models)

    @app.get("/providers")
    def providers():
        # Model choices are defined by backend/llms/models.json, not hard-coded by the UI.
        from backend.llms.classification_selection import selected_options
        options = selected_options(app.config["CLASSIFICATION_SELECTION_PATH"])
        response = jsonify({
            "default_provider": default_provider(),
            "selected_local_model": selected_local_model()["id"],
            "models": options,
            "providers": [
                {"id": "openai", "label": "OpenAI", "configured": bool(openai_api_key())},
                {"id": "local", "label": "Local · " + selected_local_model()["label"], "configured": True},
                {"id": "gemini", "label": "Gemini",
                 "configured": bool(os.getenv("GEMINI_API_KEY", "").strip())},
            ],
        })
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/model-status")
    def model_status():
        # Read-only metadata checks, independent of customer chat or RAG.
        from backend.llms.connectivity import statuses
        from backend.llms.classification_selection import selected_options
        choices = selected_options(app.config["CLASSIFICATION_SELECTION_PATH"])
        response = jsonify(statuses(models=choices))
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.post("/local-runtime-control")
    def local_runtime_control():
        """Explicitly start/stop only this Mac's loopback local model runtime.

        Never expose process control to remote clients, arbitrary web origins,
        provider APIs, or request-supplied model paths or commands.
        """
        from urllib.parse import urlsplit

        origin = request.headers.get("Origin", "")
        host = urlsplit(origin).hostname
        if (request.remote_addr not in ("127.0.0.1", "::1")
                or origin not in origins
                or host not in ("localhost", "127.0.0.1")
                or request.headers.get("X-Local-Runtime-Control") != "explicit"):
            return error("forbidden", "Local runtime control requires a trusted local UI", 403)
        body = request.get_json(silent=True)
        if (not isinstance(body, dict) or set(body) != {"action", "model_id"}
                or body["action"] not in ("stop", "start")):
            return error("invalid_action", "Supply a local model and start/stop action")
        from backend.llms.classification_selection import selected_options
        active = selected_options(app.config["CLASSIFICATION_SELECTION_PATH"])
        selected = next((entry for entry in active
                         if entry["id"] == body["model_id"] and entry["provider"] == "local"), None)
        if selected is None:
            return error("invalid_model", "Only the active local model can be controlled")
        from backend.llms.local.config import configured_model
        if selected["model"] != configured_model():
            return error("invalid_model", "Selected model is not served by the local runtime", 409)
        from backend.llms.local.control import RuntimeControlError, start, stop
        try:
            outcome = stop() if body["action"] == "stop" else start()
        except RuntimeControlError as exc:
            return error("runtime_control_failed", str(exc), 409)
        response = jsonify({"model_id": selected["id"], **outcome})
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.post("/cloud-model-test-control")
    def cloud_model_test_control():
        """Block/resume a cloud model *in this local prototype*, not at its provider."""
        from urllib.parse import urlsplit

        origin = request.headers.get("Origin", "")
        if (request.remote_addr not in ("127.0.0.1", "::1")
                or origin not in origins
                or urlsplit(origin).hostname not in ("localhost", "127.0.0.1")
                or request.headers.get("X-Local-Runtime-Control") != "explicit"):
            return error("forbidden", "Cloud test control requires the trusted local UI", 403)
        body = request.get_json(silent=True)
        if (not isinstance(body, dict) or set(body) != {"action", "model_id"}
                or body["action"] not in ("stop", "start")
                or not isinstance(body["model_id"], str)):
            return error("invalid_action", "Supply a cloud model and start/stop action")
        from backend.llms.classification_selection import selected_options
        active_models = selected_options(app.config["CLASSIFICATION_SELECTION_PATH"])
        selected = next((item for item in active_models
                         if item["id"] == body["model_id"]
                         and item["provider"] in ("openai", "gemini")), None)
        if selected is None:
            return error("invalid_model", "Only the selected cloud models can be blocked", 400)
        if body["action"] == "stop":
            order, active = selected_order(app.config["CLASSIFICATION_PRIORITY_PATH"],
                                          app.config["CLASSIFICATION_SELECTION_PATH"])
            if not active or not any(entry["model_id"] == selected["id"] for entry in order):
                return error("priority_inactive", "Save an active fallback priority before stopping models", 409)
        from backend.llms.model_test_control import set_stopped
        blocked = set_stopped(selected["id"], body["action"] == "stop")
        response = jsonify({
            "model_id": selected["id"],
            "state": "test_stopped" if blocked else "resumed",
            "detail": ("Cloud requests blocked in Shoply for fallback testing; "
                       "the cloud provider itself is still running"
                       if blocked else "Cloud model enabled again in Shoply"),
            "scope": "local_classification_only",
            "provider_stopped": False,
        })
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.route("/review-threshold", methods=["GET", "POST"])
    def review_threshold():
        # This branch owns its threshold file; no other worktree is modified.
        from backend.storage.review_settings import get_threshold, set_threshold
        if request.method == "GET":
            return jsonify({"threshold": get_threshold()})
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or set(body) != {"threshold"}:
            return error("invalid_threshold", "Expected numeric threshold from 0 to 1")
        try:
            new_value = set_threshold(body["threshold"])
        except ValueError as exc:
            return error("invalid_threshold", str(exc))
        return jsonify({"threshold": new_value})

    @app.route("/classification-priority", methods=["GET", "POST"])
    def classification_priority():
        """Staff-owned provider order for classification; no keys or ticket data."""
        location = app.config["CLASSIFICATION_PRIORITY_PATH"]
        if request.method == "POST":
            body = request.get_json(silent=True)
            if not isinstance(body, dict) or set(body) != {"order"}:
                return error("invalid_priority", "Supply the connected model slots in priority order")
            try:
                from backend.llms.connectivity import statuses
                from backend.llms.classification_selection import selected_options
                choices = selected_options(app.config["CLASSIFICATION_SELECTION_PATH"])
                connected = {item["id"] for item in statuses(models=choices)["models"]
                             if item["status"] == "connected"}
                with lock:
                    save_order(location, body["order"], connected_ids=connected)
            except ValueError as exc:
                return error("invalid_priority", str(exc))
            except OSError:
                app.logger.exception("Could not save classification model priority")
                return error("storage_error", "Priority could not be saved", 500)
        from backend.llms.classification_selection import selected_order
        with lock:
            order, active = selected_order(location, app.config["CLASSIFICATION_SELECTION_PATH"])
        response = jsonify({"task": "classification", "order": order, "active": active})
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.post("/classify")
    def classify():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return error("invalid_json", "Send a JSON object with a text field")
        # Clients can select an installed, allowlisted local model ID, never an arbitrary model.
        if set(data) - {"text", "provider", "local_model", "cloud_model"}:
            return error("unsupported_fields", "Only text, provider, local_model and cloud_model fields are accepted")
        text = data.get("text")
        if not isinstance(text, str) or not text.strip():
            return error("invalid_text", "text must be a non-empty string")
        text = text.strip()
        if len(text) > 4000:
            return error("text_too_long", "text must be at most 4000 characters")

        explicit_provider = "provider" in data
        provider = data.get("provider") if explicit_provider else default_provider()
        if not isinstance(provider, str) or provider not in PROVIDERS:
            return error("invalid_provider", "provider must be openai, gemini or local")
        if "local_model" in data and provider != "local":
            return error("invalid_model", "Local model selection requires the local provider")
        if "cloud_model" in data and provider not in ("gemini", "openai"):
            return error("invalid_model", "Cloud model selection requires OpenAI or Gemini")
        requested_model = None
        if "cloud_model" in data:
            from backend.llms.registry import validate_cloud_model
            try:
                requested_model = validate_cloud_model(provider, data["cloud_model"])
            except ValueError:
                return error("invalid_model", "Unknown or unavailable cloud model")
        if "local_model" in data:
            try:
                requested_model = resolve_model(data["local_model"])["model"]
            except ValueError:
                return error("invalid_model", "Unknown or unavailable local model")

        # Explicit overrides must not escape the same active project catalog.
        from backend.llms.classification_selection import selected_options
        allowed_models = {(entry["provider"], entry["model"])
                          for entry in selected_options(app.config["CLASSIFICATION_SELECTION_PATH"])}
        if requested_model is not None and (provider, requested_model) not in allowed_models:
            return error("invalid_model", "Model is not active in this project")
        if (explicit_provider and requested_model is None
                and app.config["CLASSIFICATION_SELECTION_PATH"].is_file()):
            from backend.llms.registry import active_model_configuration
            groups = active_model_configuration(selection_path=app.config["CLASSIFICATION_SELECTION_PATH"])
            active_for_provider = next((group["models"] for group in groups["llms"]
                                        if group["id"] == provider), [])
            if active_for_provider:
                requested_model = active_for_provider[0]["model"]

        priority = selected_order(app.config["CLASSIFICATION_PRIORITY_PATH"],
                                  app.config["CLASSIFICATION_SELECTION_PATH"])
        try:
            classification = classify_ticket(
                text, provider=provider, explicit_provider=explicit_provider, model=requested_model,
                priority=priority,
                adapters={"local": classify_with_local, "openai": classify_with_openai,
                          "gemini": classify_with_gemini},
                logger=app.logger,
            )
        except ProviderNotConfigured:
            return error("provider_not_configured", "Selected provider is not configured on the server", 503)
        except ProviderUnavailable as exc:
            if explicit_provider or not priority[1] or not priority[0]:
                # Manual provider selection and inactive priority are not a dynamic
                # fallback chain; preserve their existing error behavior.
                return error("provider_unavailable", str(exc), 502)

            # All enabled priority entries were exhausted without a prediction.
            # Never invent a category, confidence, model, or customer reply.
            case = {
                "ticket_id": "T-" + uuid.uuid4().hex[:12].upper(),
                "text": text,
                "category": None,
                "dataset_label": None,
                "confidence": None,
                "status": "human_review",
                "customer_reply": None,
                "review_required": True,
                "review_reason": "all_models_unavailable",
                "reply_confirmed": False,
                "model_version": None,
                "requested_provider": priority[0][0]["provider"],
                "provider": None,
                "fallback_used": False,
            }
            with lock:
                store_case(case)
            return jsonify(case)

        prediction = classification.prediction
        review_required = requires_human_review(prediction.confidence, get_threshold())
        ticket_id = "T-" + uuid.uuid4().hex[:12].upper()
        case = {
            "ticket_id": ticket_id,
            "text": text,
            "category": prediction.category,
            "dataset_label": dataset_label_for(prediction.category),
            "confidence": prediction.confidence,
            "status": "human_review" if review_required else "classified",
            "customer_reply": suggest_customer_reply(prediction.category),
            "review_required": review_required,
            "reply_confirmed": False,
            "model_version": prediction.model_version,
            "requested_provider": classification.requested_provider,
            "provider": classification.provider,
            "fallback_used": classification.fallback_used,
        }
        with lock:
            store_case(case)
        return jsonify(case)

    @app.get("/cases")
    def cases_list():
        """Return cases by creation time; legacy cases with unknown dates come last."""
        allowed = {"status", "category"}
        if set(request.args) - allowed or any(len(request.args.getlist(k)) != 1 for k in request.args):
            return error("invalid_filter", "Use one status and/or category filter")
        status, category = request.args.get("status"), request.args.get("category")
        if status is not None and status not in {"classified", "human_review", "reviewed"}:
            return error("invalid_filter", "Unknown status")
        if category is not None and (not category.strip() or len(category) > 120):
            return error("invalid_filter", "category must be a non-empty value up to 120 characters")
        with lock:
            cases = case_storage.list_cases(case_db, status=status, category=category)
        return jsonify(cases)

    @app.get("/case/<ticket_id>")
    def case_detail(ticket_id):
        with lock:
            case = load_case(ticket_id)
            if case is None:
                return error("not_found", "Unknown ticket", 404)
            return jsonify(case)

    @app.post("/review")
    def review():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return error("invalid_json", "Send a JSON review object")
        ticket_id = data.get("ticket_id")
        if not isinstance(ticket_id, str) or not ticket_id:
            return error("invalid_ticket_id", "ticket_id is required")

        with lock:
            case = load_case(ticket_id)
            if case is None:
                return error("not_found", "Unknown ticket", 404)
            if case.get("reply_confirmed"):
                return error("already_reviewed", "Ticket has already been reviewed", 409)
            try:
                feedback_record, review_result = validate_review(case, data)
                append_review(app.config["REVIEW_PATH"], feedback_record)
            except ReviewError as exc:
                return error("invalid_review", str(exc))
            except OSError:
                app.logger.exception("Could not write review feedback")
                return error("storage_error", "Review could not be saved", 500)

            case.update({
                "category": review_result["final_category"],
                "dataset_label": dataset_label_for(review_result["final_category"]),
                "customer_reply": review_result["customer_reply"],
                "status": "reviewed",
                "review_required": False,
                "reply_confirmed": True,
            })
            store_case(case)
        return jsonify(review_result)

    from backend.observation.integration import install_flask
    install_flask(app)
    return app



app = create_app()

if __name__ == "__main__":
    port = int(os.getenv("BACKEND_PORT", "8001"))
    app.run(host="127.0.0.1", port=port, debug=False)
