import json
import tempfile
import unittest
from pathlib import Path

from evaluation import evaluate_detections, iou
from experiment import build_experiment_manifest, compare_metrics


class EvaluationTests(unittest.TestCase):
    def test_iou_is_one_for_identical_boxes(self):
        self.assertEqual(iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)

    def test_evaluation_counts_matches_false_positives_and_misses(self):
        truth = [{"frame": 1, "box": [0, 0, 10, 10]}, {"frame": 2, "box": [0, 0, 10, 10]}]
        predictions = [{"frame": 1, "box": [0, 0, 10, 10]}, {"frame": 2, "box": [20, 20, 30, 30]}]
        result = evaluate_detections(truth, predictions)
        self.assertEqual(result["true_positives"], 1)
        self.assertEqual(result["false_positives"], 1)
        self.assertEqual(result["false_negatives"], 1)
        self.assertEqual(result["f1"], 0.5)

    def test_experiment_identity_changes_with_data_or_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            dataset = Path(directory) / "labels.json"
            dataset.write_text(json.dumps([{"frame": 1}]), encoding="utf-8")
            first = build_experiment_manifest({"confidence": 0.4}, dataset, "abc123")
            repeated = build_experiment_manifest({"confidence": 0.4}, dataset, "abc123")
            changed = build_experiment_manifest({"confidence": 0.5}, dataset, "abc123")
        self.assertEqual(first["experiment_id"], repeated["experiment_id"])
        self.assertNotEqual(first["experiment_id"], changed["experiment_id"])

    def test_metric_comparison_reports_candidate_delta(self):
        self.assertEqual(compare_metrics({"f1": 0.6}, {"f1": 0.75}), {"f1": 0.15})


if __name__ == "__main__":
    unittest.main()
