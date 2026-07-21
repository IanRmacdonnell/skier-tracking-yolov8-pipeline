import json
import tempfile
import unittest
from pathlib import Path

from benchmark_io import build_manifest, load_annotations, partition_annotations, validate_annotations


class BenchmarkIoTests(unittest.TestCase):
    def test_loads_csv_into_normalized_xyxy_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.csv"
            path.write_text("frame,track_id,x1,y1,x2,y2\n1,skier-1,10,20,30,60\n", encoding="utf-8")
            rows = load_annotations(path)
        self.assertEqual(rows[0]["box"], [10.0, 20.0, 30.0, 60.0])

    def test_validation_rejects_duplicates_and_invalid_boxes(self):
        rows = [
            {"frame": 1, "track_id": "skier-1", "box": [0, 0, 10, 10]},
            {"frame": 1, "track_id": "skier-1", "box": [10, 10, 5, 20]},
        ]
        errors = validate_annotations(rows)
        self.assertTrue(any("duplicate" in error for error in errors))
        self.assertTrue(any("positive XYXY" in error for error in errors))

    def test_partitions_are_deterministic_and_non_overlapping(self):
        rows = [{"frame": frame, "track_id": "skier-1", "box": [0, 0, 10, 10]} for frame in range(1, 11)]
        partitions = partition_annotations(rows)
        self.assertEqual([row["frame"] for row in partitions["test"]], [10])
        self.assertEqual([row["frame"] for row in partitions["validation"]], [5])
        self.assertEqual(sum(map(len, partitions.values())), 10)

    def test_manifest_requires_provenance_and_fingerprints_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.json"
            path.write_text(json.dumps([{"frame": 1}]), encoding="utf-8")
            rows = [{"frame": 1, "track_id": "skier-1", "box": [0, 0, 10, 10]}]
            manifest = build_manifest(path, rows, "CC-BY-4.0", "Owned test footage")
            with self.assertRaises(ValueError):
                build_manifest(path, rows, "", "")
        self.assertEqual(len(manifest["source_sha256"]), 64)
        self.assertEqual(manifest["frame_count"], 1)


if __name__ == "__main__":
    unittest.main()
