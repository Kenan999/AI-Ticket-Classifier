"""Real localhost API contract with a deterministic adapter and temporary storage.

This verifies HTTP/persistence/review behavior, not model classification quality.
Provider transport is blocked in the test child; no real credentials are read.
"""

import csv
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[2]


def request_json(base_url, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        base_url + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="GET" if payload is None else "POST",
    )
    with urllib.request.urlopen(request, timeout=2) as response:
        assert response.status == 200
        return json.load(response)


def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    with tempfile.TemporaryDirectory() as temp:
        review_csv = Path(temp) / "reviews.csv"
        env = os.environ.copy()
        env["BACKEND_PORT"] = str(port)
        env["REVIEW_CSV_PATH"] = str(review_csv)
        env["LLM_PROVIDER"] = "local"
        env["PROVIDER_ENV_FILE"] = str(Path(temp) / "absent.env")
        observation = Path(temp) / "observation.json"
        observation.write_text(json.dumps({
            "database": {"type": "sqlite", "path": str(Path(temp) / "observation.sqlite")},
            "recording": {"enabled": False},
        }))
        env["OBSERVATION_CONFIG"] = str(observation)
        # A real HTTP server, with model output explicitly controlled by this test.
        # Prevent any accidental outbound provider call, including localhost models.
        server_code = """
import os
import socket
from unittest.mock import patch
from backend.app import create_app
from backend.core.categories import PredictionResult
def no_provider_network(*args, **kwargs):
    raise AssertionError("Provider network is forbidden in the HTTP contract smoke test")
socket.socket.connect = no_provider_network
fixtures = {
    "My order arrived damaged.": PredictionResult("REFUND", 0.9, "local:offline-fixture"),
    "I need help with something": PredictionResult("CONTACT", 0.2, "local:offline-fixture"),
}
def fixture_prediction(text, **kwargs):
    return fixtures[text]
app = create_app()
with patch("backend.app.classify_with_local", side_effect=fixture_prediction), patch(
        "backend.app.get_threshold", return_value=0.75):
    app.run(host="127.0.0.1", port=int(os.environ["BACKEND_PORT"]), use_reloader=False)
"""
        process = subprocess.Popen(
            [sys.executable, "-c", server_code],
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        base_url = "http://127.0.0.1:{}".format(port)
        try:
            for attempt in range(50):
                if process.poll() is not None:
                    raise RuntimeError("Backend server exited before becoming ready")
                try:
                    if request_json(base_url, "/health")["status"] == "ok":
                        break
                except (OSError, ValueError):
                    time.sleep(0.1)
            else:
                raise RuntimeError("Backend server did not start")

            classified = request_json(
                base_url, "/classify", {"text": "My order arrived damaged.", "provider": "local"}
            )
            assert classified["category"] == "REFUND"
            assert classified["status"] == "classified"
            assert 0 <= classified["confidence"] <= 1
            assert classified["reply_confirmed"] is False
            assert classified["provider"] == "local"
            assert classified["model_version"] == "local:offline-fixture"
            assert classified["fallback_used"] is False

            uncertain = request_json(
                base_url, "/classify", {"text": "I need help with something", "provider": "local"}
            )
            assert uncertain["status"] == "human_review"
            assert uncertain["review_required"] is True
            assert uncertain["reply_confirmed"] is False

            reviewed = request_json(base_url, "/review", {
                "ticket_id": uncertain["ticket_id"],
                "decision": "correct",
                "reviewer": "HTTP test",
                "final_category": "CONTACT",
                "customer_reply": "A support agent will investigate.",
            })
            assert reviewed["status"] == "reviewed"
            assert reviewed["final_category"] == "CONTACT"
            assert reviewed["reply_confirmed"] is True
            case = request_json(base_url, "/case/" + uncertain["ticket_id"])
            assert case["reply_confirmed"] is True

            try:
                request_json(base_url, "/classify", {"text": ""})
                raise AssertionError("Invalid text was accepted")
            except urllib.error.HTTPError as exc:
                assert exc.code == 400
                assert "error" in json.loads(exc.read().decode("utf-8"))

            with review_csv.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            assert len(rows) == 1
            assert rows[0]["final_label"] == "CONTACT"
            print("HTTP smoke test OK: /health, /classify, /review, /case, validation and CSV")
        finally:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)


if __name__ == "__main__":
    main()
