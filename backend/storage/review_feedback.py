"""Append validated human-review feedback to the local CSV repository."""
import csv
from pathlib import Path

_CSV_FIELDS = [
    "request_id",
    "predicted_label",
    "final_label",
    "decision",
    "reviewer",
    "comment",
    "model_version",
    "confidence",
    "final_reply",
    "reviewed_at",
]

def append_review(csv_path, record):
    """Persist an already-validated review record."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=_CSV_FIELDS)
        if needs_header:
            writer.writeheader()
        writer.writerow(record)

