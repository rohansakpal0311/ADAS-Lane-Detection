
import unittest
import numpy as np

from src.lane_detection import calculate_lane_confidence


class TestLaneConfidence(unittest.TestCase):

    def test_missing_left_lane(self):
        confidence, status = calculate_lane_confidence(
            [], [(600, 300)], None,
            np.array([0.0, 0.0, 600.0]),
            1280, 720
        )

        self.assertEqual(confidence, 0.0)
        self.assertEqual(status, "LOW")

    def test_missing_right_lane(self):
        confidence, status = calculate_lane_confidence(
            [(300, 300)], [], 
            np.array([0.0, 0.0, 300.0]),
            None,
            1280, 720
        )

        self.assertEqual(confidence, 0.0)
        self.assertEqual(status, "LOW")

    def test_high_confidence_for_good_lanes(self):
        y = np.linspace(300, 719, 100)

        left_points = [
            (int(300 + 0.05 * (719 - value)), int(value))
            for value in y
        ]

        right_points = [
            (int(900 - 0.05 * (719 - value)), int(value))
            for value in y
        ]

        left_fit = np.polyfit(
            [point[1] for point in left_points],
            [point[0] for point in left_points],
            2
        )

        right_fit = np.polyfit(
            [point[1] for point in right_points],
            [point[0] for point in right_points],
            2
        )

        confidence, status = calculate_lane_confidence(
            left_points,
            right_points,
            left_fit,
            right_fit,
            1280,
            720
        )

        self.assertGreaterEqual(confidence, 80)
        self.assertEqual(status, "HIGH")

    def test_invalid_geometry(self):
        y = list(range(300, 720, 5))

        left_points = [(300, value) for value in y]
        right_points = [(350, value) for value in y]

        left_fit = np.polyfit(y, [300] * len(y), 2)
        right_fit = np.polyfit(y, [350] * len(y), 2)

        confidence, status = calculate_lane_confidence(
            left_points,
            right_points,
            left_fit,
            right_fit,
            1280,
            720
        )

        self.assertLess(confidence, 80)
        self.assertNotEqual(status, "HIGH")


if __name__ == "__main__":
    unittest.main()
