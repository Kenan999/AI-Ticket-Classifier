#!/usr/bin/env python3
"""Build small verified, ticket-free reference summaries for both rollback worktrees.

Reads the completed 24-Nov-2026 original CSVs without editing source files.
Only category metrics / confusion counts and total metrics are kept.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from backend.evaluation.evaluate import per_category_scores, macro_f1, accuracy

PROJECTS = ROOT.parent
SWEEP_ID = "03f6d9bafd974bf3809ea810737be3c8"
SOURCE = PROJECTS / "AI-Ticket-Classifier/results/evaluation/sweeps" / SWEEP_ID
DEST_ROOTS = [ROOT]
SIZE = {"smoke": 45, "validation": 180, "final": 1800}
SHA = {
    "smoke": {
        "V1": "000a738b01b05f3dc5d323cfe63de83c1ec386539585e4d2c32efbb602015cd4",
        "V2": "76bc7924753b8d555a11e42535b4aa377e3d752e0633b474394014e73def0759",
        "V3": "d73e69f98b6c7582a92bf5397b38e4c8cc20c57b6deaafd0a3545adc0f287300",
    },
    "validation": {
        "V1": "94b2fa7e075ba43a64b0f7aae71e89b0b35a9de6924c2f9c95a9f7fba0275d42",
        "V2": "3e6681f2187e0319b7e58ce532ce2f65d8a0fed30264eec1189e37492d4a5db7",
        "V3": "adc62c8d2c7b60de646621b05acd592c6563ed81b17bc9081a494fae121fa3ae",
    },
    "final": {
        "V1": "54c03365bc2a1240391cad1849bce5a863d4118a9090e98532c9d0c6335016b2",
        "V2": "32ae0359bec0721950fa6e9e9f6a1f6236ee844a61964006a45324207553a015",
        "V3": "01c4b085b3c6202acb26a474bd882f46384cde00349ed1e3945dd4b52dbae3c1",
    },
}

def aggregate():
    output = {
        "schema": 1,
        "provenance": "24 Nov 2026 original completed automated evaluation; GPT-4.1; no rollback results measured",
        "original_sweep_id": SWEEP_ID,
        "model": "gpt-4.1",
        "provider": "openai",
        "tests": {},
    }
    for mode, count in SIZE.items():
        output["tests"][mode] = {}
        for prompt in ("V1", "V2", "V3"):
            name = f"{mode}_openai-gpt41-{prompt.lower()}_batch.csv"
            source = SOURCE / name
            actual_sha = hashlib.sha256(source.read_bytes()).hexdigest()
            assert actual_sha == SHA[mode][prompt], f"Source checksum changed: {source}"
            with source.open(newline="", encoding="utf-8-sig") as f:
                records = list(csv.DictReader(f))
            assert len(records) == count, (mode, prompt, len(records))
            assert not any(
                r["model_version"] != "openai:gpt-4.1:batch-v1"
                or r["prompt_version"] != prompt or r["error"].strip()
                for r in records
            ), f"Invalid source or errors: {mode}/{prompt}"
            minimal = [
                {"expected": row["expected"], "predicted": row["predicted"],
                 "correct": row["expected"] == row["predicted"]}
                for row in records
            ]
            counts = {}
            for row in minimal:
                source_label = row["expected"]
                prediction = row["predicted"]
                counts.setdefault(source_label, {})
                counts[source_label][prediction] = counts[source_label].get(prediction, 0) + 1
            actual_count = sum(sum(v.values()) for v in counts.values())
            assert actual_count == count
            category_scores = per_category_scores(minimal)
            assert len(category_scores) == 9, (mode, prompt, list(category_scores))
            result = {
                "model": "gpt-4.1",
                "prompt_version": prompt,
                "method": f"openai-gpt41-{prompt.lower()}",
                "ticket_count": count,
                "correct_count": sum(r["correct"] for r in minimal),
                "accuracy": accuracy(minimal),
                "macro_f1": macro_f1(minimal),
                "scores": category_scores,
                "confusion": counts,
                "source_sha256": actual_sha,
            }
            output["tests"][mode][prompt] = result
            print(mode, prompt, result["correct_count"], "/", count,
                  "accuracy", f"{result['accuracy']*100:.2f}%")
    return output

def main():
    payload = aggregate()
    for root in DEST_ROOTS:
        destination = root / "results/evaluation/rollback_reference_summary.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(payload,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
        print("Wrote",destination, "bytes",destination.stat().st_size)
        # Clean up only our earlier full-ticket imports, and only when hashes still match.
        old = root / "results/evaluation/reference_samples"
        for mode in SIZE:
            sample = old / f"{mode}_openai-gpt41-v2_batch.csv"
            if sample.exists():
                assert hashlib.sha256(sample.read_bytes()).hexdigest() == SHA[mode]["V2"]
                sample.unlink()
                print("Removed no-longer-needed full-ticket copy:", sample.name)
        manifest = old / "manifest.json"
        if manifest.is_file():
            content = json.loads(manifest.read_text())
            assert content.get("sweep") == SWEEP_ID, "Unknown manifest; leaving unchanged"
            manifest.unlink()
        if old.exists() and not list(old.iterdir()):
            old.rmdir()

if __name__ == "__main__":
    main()
