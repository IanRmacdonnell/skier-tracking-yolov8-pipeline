"""Stable experiment manifests for reproducible tracker comparisons."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_experiment_manifest(config: Dict[str, object], dataset_path: Path, code_version: str = "local") -> Dict[str, object]:
    dataset_hash = file_sha256(dataset_path)
    identity = json.dumps({"config": config, "dataset_sha256": dataset_hash, "code_version": code_version}, sort_keys=True)
    return {
        "experiment_id": hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16],
        "code_version": code_version,
        "dataset": str(dataset_path),
        "dataset_sha256": dataset_hash,
        "config": config,
    }


def compare_metrics(baseline: Dict[str, float], candidate: Dict[str, float]) -> Dict[str, float]:
    comparable = sorted(set(baseline) & set(candidate))
    return {key: round(float(candidate[key]) - float(baseline[key]), 6) for key in comparable}
