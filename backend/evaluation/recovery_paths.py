"""Paths for optional, read-only evaluation recovery summaries.

The default paths are local and Git-ignored. Developers may override them
through their backend/.env configuration.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLOUD_STATUS = Path(os.getenv(
    "CLOUD_RECOVERY_STATUS_PATH",
    str(ROOT / "results/evaluation/recovery_sources/cloud/status.json"),
)).expanduser()
LOCAL_STATUS = Path(os.getenv(
    "LOCAL_RECOVERY_STATUS_PATH",
    str(ROOT / "results/evaluation/recovery_sources/local/status.json"),
)).expanduser()
