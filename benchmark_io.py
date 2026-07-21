"""Validated, provenance-aware ingestion for real skier benchmarks."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_annotations(path: Path) -> List[Dict[str, object]]:
    if path.suffix.lower() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
    elif path.suffix.lower() == ".csv":
        with path.open("r", newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
    else:
        raise ValueError("Annotations must be JSON or CSV.")
    normalized = []
    for row in rows:
        box = row.get("box")
        if box is None:
            box = [row.get("x1"), row.get("y1"), row.get("x2"), row.get("y2")]
        normalized.append({
            "frame": int(row["frame"]),
            "track_id": str(row.get("track_id") or "skier-1"),
            "box": [float(value) for value in box],
        })
    return normalized


def validate_annotations(rows: Iterable[Dict[str, object]]) -> List[str]:
    errors, seen = [], set()
    for index, row in enumerate(rows, start=1):
        frame = int(row.get("frame", -1))
        track_id = str(row.get("track_id", ""))
        box = row.get("box", [])
        key = (frame, track_id)
        if frame < 0:
            errors.append(f"row {index}: frame must be non-negative")
        if not track_id:
            errors.append(f"row {index}: track_id is required")
        if key in seen:
            errors.append(f"row {index}: duplicate frame/track pair {key}")
        seen.add(key)
        if len(box) != 4:
            errors.append(f"row {index}: box must contain four coordinates")
            continue
        x1, y1, x2, y2 = map(float, box)
        if min(x1, y1) < 0 or x2 <= x1 or y2 <= y1:
            errors.append(f"row {index}: box must be positive XYXY coordinates")
    return errors


def partition_annotations(rows: Iterable[Dict[str, object]], validation_every: int = 5, test_every: int = 10) -> Dict[str, List[Dict[str, object]]]:
    partitions = {"train": [], "validation": [], "test": []}
    for row in sorted(rows, key=lambda item: (int(item["frame"]), str(item["track_id"]))):
        frame = int(row["frame"])
        if test_every > 0 and frame % test_every == 0:
            partitions["test"].append(row)
        elif validation_every > 0 and frame % validation_every == 0:
            partitions["validation"].append(row)
        else:
            partitions["train"].append(row)
    return partitions


def build_manifest(source_path: Path, rows: List[Dict[str, object]], license_name: str, source_description: str) -> Dict[str, object]:
    if not license_name.strip() or not source_description.strip():
        raise ValueError("A license and source description are required for a publishable benchmark.")
    frames = sorted({int(row["frame"]) for row in rows})
    return {
        "schema_version": "1.0",
        "source_file": source_path.name,
        "source_sha256": file_sha256(source_path),
        "license": license_name.strip(),
        "source_description": source_description.strip(),
        "annotation_count": len(rows),
        "frame_count": len(frames),
        "frame_min": min(frames) if frames else None,
        "frame_max": max(frames) if frames else None,
        "track_count": len({str(row["track_id"]) for row in rows}),
    }
