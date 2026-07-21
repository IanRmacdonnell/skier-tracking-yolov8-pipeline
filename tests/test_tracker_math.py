import unittest

import numpy as np

from tracker_math import box_iou, clamp_box, smooth_box, xywh_to_xyxy, xyxy_to_xywh


class TrackerMathTests(unittest.TestCase):
    def test_box_conversions_round_trip(self):
        box = (12.0, 20.0, 40.0, 60.0)
        self.assertEqual(xyxy_to_xywh(xywh_to_xyxy(box)), (12, 20, 40, 60))

    def test_iou_handles_overlap_and_disjoint_boxes(self):
        self.assertAlmostEqual(box_iou(np.array([0, 0, 10, 10]), np.array([5, 5, 15, 15])), 25 / 175)
        self.assertEqual(box_iou(np.array([0, 0, 2, 2]), np.array([3, 3, 5, 5])), 0.0)

    def test_clamp_box_keeps_coordinates_inside_frame(self):
        result = clamp_box(np.array([-10, -20, 500, 400]), (100, 200, 3))
        np.testing.assert_array_equal(result, np.array([0.0, 0.0, 199.0, 99.0]))

    def test_smoothing_clamps_invalid_factor(self):
        old = np.array([0, 0, 10, 10])
        new = np.array([10, 10, 20, 20])
        np.testing.assert_allclose(smooth_box(old, new, 2), (0.98 * old) + (0.02 * new))


if __name__ == "__main__":
    unittest.main()
