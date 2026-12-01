"""Owner-local controls for the project MLX runtime; never control cloud models.

Browser control is authorized by the Flask application, which only accepts
same-machine, trusted-origin explicit actions. The model server separately
authenticates shutdown with its private runtime token.
"""
from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import secrets
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import monotonic, sleep
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[3]
TOKEN_FILE = Path(os.environ.get("LOCAL_RUNTIME_CONTROL_FILE") or ROOT / "results" / "local_runtime_control.json").expanduser()
RUNTIME_LOG = ROOT / "results" / "local_runtime_ui.log"


class RuntimeControlError(Exception):
    """Expected control failure; message contains no user or provider secrets."""


def address():
    from .config import configured_endpoint
    endpoint = urlsplit(configured_endpoint())
    if (endpoint.scheme != "http" or endpoint.hostname not in ("127.0.0.1", "localhost")
            or not endpoint.port or endpoint.path != "/v1/chat/completions"
            or endpoint.username or endpoint.password or endpoint.query or endpoint.fragment):
        raise RuntimeControlError("Only a loopback MLX runtime can be controlled")
    return endpoint.hostname, endpoint.port


def _request(method, route, token=None, timeout=1.5):
    host, port = address()
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        headers = {"X-Local-Runtime-Token": token} if token else {}
        conn.request(method, route, body=b"{}" if method == "POST" else None, headers=headers)
        response = conn.getresponse()
        return response.status, response.read(131072)
    finally:
        conn.close()


def available():
    try:
        status, _ = _request("GET", "/v1/models", timeout=0.6)
        return status == 200
    except (OSError, TimeoutError, http.client.HTTPException, RuntimeControlError):
        return False


def _token():
    try:
        content = json.loads(TOKEN_FILE.read_text(encoding="utf-8"))
        _, port = address()
        if (content.get("port") != port or not isinstance(content.get("token"), str)
                or len(content["token"]) < 40):
            return None
        return content["token"]
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def publish_token(token, port):
    """Called by the runtime before serving; token never enters HTTP responses."""
    TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile("w", encoding="utf-8", dir=TOKEN_FILE.parent,
                                prefix=".runtime-control-", delete=False) as handle:
            temp = Path(handle.name)
            os.chmod(temp, 0o600)
            json.dump({"token": token, "pid": os.getpid(), "port": port}, handle)
        os.replace(temp, TOKEN_FILE)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def clear_token(token):
    """Do not erase a token belonging to a newly started runtime."""
    try:
        data = json.loads(TOKEN_FILE.read_text(encoding="utf-8"))
        if secrets.compare_digest(data.get("token", ""), token):
            TOKEN_FILE.unlink(missing_ok=True)
    except (OSError, ValueError, TypeError):
        pass


def stop():
    if not available():
        return {"state": "stopped", "detail": "Local model runtime is already offline"}
    token = _token()
    if not token:
        raise RuntimeControlError("Running local model needs a managed restart before UI stop is available")
    try:
        status, _ = _request("POST", "/_internal/stop", token=token)
    except (OSError, TimeoutError, http.client.HTTPException) as exc:
        raise RuntimeControlError("Local model did not acknowledge the stop command") from exc
    if status != 202:
        raise RuntimeControlError("Local model rejected the authenticated stop request")
    until = monotonic() + 4.0
    while monotonic() < until:
        if not available():
            return {"state": "stopped", "detail": "Local model process stopped"}
        sleep(0.1)
    return {"state": "stopping", "detail": "Stop requested; runtime is shutting down"}


def start():
    if available():
        return {"state": "running", "detail": "Local model runtime is already running"}
    executable = ROOT / "results" / "local_ai_venv" / "bin" / "python"
    if not executable.is_file():
        raise RuntimeControlError("Local MLX runtime environment is not installed")
    RUNTIME_LOG.parent.mkdir(parents=True, exist_ok=True)
    # Fixed module and executable: user input can never supply a command, path or port.
    env = {key: value for key, value in os.environ.items()
           if key in {"HOME", "PATH", "TMPDIR", "LANG", "PYTHONPATH", "HF_HOME",
                      "HUGGINGFACE_HUB_CACHE", "LOCAL_LLM_MODEL", "LOCAL_LLM_ENDPOINT",
                      "LOCAL_RUNTIME_CONTROL_FILE"}
           or key.startswith("LC_")}
    _, port = address()
    env["LOCAL_LLM_PORT"] = str(port)
    with open(RUNTIME_LOG, "ab", buffering=0) as log:
        os.chmod(RUNTIME_LOG, 0o600)
        try:
            subprocess.Popen(
                [str(executable), "-m", "backend.llms.local.runtime"],
                cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
        except OSError as exc:
            raise RuntimeControlError("Could not launch the local model runtime") from exc
    until = monotonic() + 6.0
    while monotonic() < until:
        if available():
            return {"state": "running", "detail": "Local model runtime started"}
        sleep(0.1)
    raise RuntimeControlError("Local model did not become ready; check the local runtime log")
