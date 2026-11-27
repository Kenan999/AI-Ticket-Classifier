"""Explicit SQLite initialization; importing this module creates no files."""

import json
import os
import sqlite3
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = Path(__file__).with_name("config.json")


def load_config(config_path=None):
    """Load shared settings and apply the explicit isolated-database override."""
    selected = config_path or os.environ.get("OBSERVATION_CONFIG", DEFAULT_CONFIG)
    config = json.loads(Path(selected).read_text(encoding="utf-8"))
    override = os.environ.get("OBSERVATION_DB_PATH", "").strip()
    if override:
        config["database"] = {**config["database"], "path": override}
    return config


def database_path(config):
    settings = config["database"]
    if settings.get("type") != "sqlite":
        raise ValueError("Observation requires a SQLite database")
    location = os.environ.get("OBSERVATION_DB_PATH", "").strip() or settings.get("path")
    if not isinstance(location, str) or not location.strip():
        raise ValueError("A non-empty SQLite database path is required")
    path = Path(location).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def initialize_database(config_path=None):
    """Initialize only the configured database; preserve existing records."""
    path = database_path(load_config(config_path))
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA schema_version").fetchone()
    finally:
        connection.close()
    return path


if __name__ == "__main__":
    print(initialize_database())
