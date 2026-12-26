
import unittest

from src.lane_detection import (
    check_lane_departure,
    calculate_vehicle_position
)


class TestLaneDeparture(unittest.TestCase):

    # Existing tests

    def test_vehicle_centred(self):
        result = check_lane_departure(0)
        self.assertEqual(result, "NORMAL: VEHICLE CENTRED")

    def test_vehicle_right_of_lane(self):
        result = check_lane_departure(80)
        self.assertEqual(result, "WARNING: VEHICLE RIGHT OF LANE")

    def test_vehicle_left_of_lane(self):
        result = check_lane_departure(-80)
        self.assertEqual(result, "WARNING: VEHICLE LEFT OF LANE")

    def test_lane_detection_unavailable(self):
        result = check_lane_departure(None)
        self.assertEqual(result, "LANE DETECTION UNAVAILABLE")

    # New percentage-based tests

    def test_relative_vehicle_centred(self):
        result = check_lane_departure(0, 0)
        self.assertEqual(result, "NORMAL: VEHICLE CENTRED")

    def test_vehicle_slightly_right(self):
        result = check_lane_departure(20, 5)
        self.assertEqual(result, "NORMAL: VEHICLE CENTRED")

    def test_vehicle_slightly_left(self):
        result = check_lane_departure(-20, -5)
        self.assertEqual(result, "NORMAL: VEHICLE CENTRED")

    def test_vehicle_significantly_right(self):
        result = check_lane_departure(40, 15)
        self.assertEqual(result, "WARNING: VEHICLE RIGHT OF LANE")

    def test_vehicle_significantly_left(self):
        result = check_lane_departure(-40, -15)
        self.assertEqual(result, "WARNING: VEHICLE LEFT OF LANE")

    def test_vehicle_at_right_threshold(self):
        result = check_lane_departure(20, 10)
        self.assertEqual(result, "NORMAL: VEHICLE CENTRED")

    def test_vehicle_at_left_threshold(self):
        result = check_lane_departure(-20, -10)
        self.assertEqual(result, "NORMAL: VEHICLE CENTRED")


if __name__ == "__main__":
    unittest.main()
