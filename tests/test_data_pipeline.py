import argparse
import unittest

from tracking_data_pipeline import build_metrics, build_review_queue, normalize_frames


class DataPipelineTests(unittest.TestCase):
    def setUp(self):
        self.frames = normalize_frames(
            [
                {"frame": "1", "state": "LOCKED", "source": "yolo", "accepted_score": "1.4", "accepted_appearance": "0.96", "missed_frames": "0", "tracker_gap": "0"},
                {"frame": "2", "state": "PREDICTING", "source": "prediction", "accepted_score": "0.8", "accepted_appearance": "0.72", "missed_frames": "1", "tracker_gap": "3"},
                {"frame": "3", "state": "LOST", "source": "flow", "accepted_score": "", "accepted_appearance": "", "missed_frames": "2", "tracker_gap": "4"},
            ],
            "demo-run",
        )

    def test_quality_metrics_capture_tracking_failure_modes(self):
        metrics = build_metrics(self.frames, "demo-run")
        self.assertAlmostEqual(metrics["lock_rate"], 1 / 3, places=6)
        self.assertEqual(metrics["lost_frames"], 1)
        self.assertEqual(metrics["longest_non_locked_streak"], 2)
        self.assertEqual(metrics["max_tracker_gap"], 4)

    def test_review_queue_prioritizes_weak_frames(self):
        args = argparse.Namespace(min_score=1.1, min_appearance=0.9, max_tracker_gap=2)
        queue = build_review_queue(self.frames, args)
        self.assertEqual([row["frame"] for row in queue], [2, 3])
        self.assertIn("low_score", queue[0]["reason"])
        self.assertEqual(queue[1]["priority"], 3)


if __name__ == "__main__":
    unittest.main()
