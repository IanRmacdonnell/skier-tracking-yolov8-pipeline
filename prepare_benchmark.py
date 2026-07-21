"""Normalize and validate a legally shareable skier benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from benchmark_io import build_manifest, load_annotations, partition_annotations, validate_annotations


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a provenance-aware skier benchmark.")
    parser.add_argument("annotations", type=Path, help="CSV or JSON annotations")
    parser.add_argument("--output", type=Path, default=Path("benchmarks/real"))
    parser.add_argument("--license", required=True, help="Dataset or footage license")
    parser.add_argument("--source", required=True, help="Human-readable source and ownership description")
    parser.add_argument("--validation-every", type=int, default=5)
    parser.add_argument("--test-every", type=int, default=10)
    args = parser.parse_args()

    rows = load_annotations(args.annotations)
    errors = validate_annotations(rows)
    if errors:
        raise SystemExit("Benchmark validation failed:\n- " + "\n- ".join(errors))
    partitions = partition_annotations(rows, args.validation_every, args.test_every)
    manifest = build_manifest(args.annotations, rows, args.license, args.source)
    manifest["partitions"] = {name: len(items) for name, items in partitions.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "annotations.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (args.output / "partitions.json").write_text(json.dumps(partitions, indent=2), encoding="utf-8")
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
