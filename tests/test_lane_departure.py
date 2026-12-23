
import unittest

from src.lane_detection import check_lane_departure


class TestLaneDeparture(unittest.TestCase):

    def test_vehicle_centred(self):
        result = check_lane_departure(0)

        self.assertEqual(
            result,
            "NORMAL: VEHICLE CENTRED"
        )

    def test_vehicle_right_of_lane(self):
        result = check_lane_departure(80)

        self.assertEqual(
            result,
            "WARNING: VEHICLE RIGHT OF LANE"
        )

    def test_vehicle_left_of_lane(self):
        result = check_lane_departure(-80)

        self.assertEqual(
            result,
            "WARNING: VEHICLE LEFT OF LANE"
        )

    def test_lane_detection_unavailable(self):
        result = check_lane_departure(None)

        self.assertEqual(
            result,
            "LANE DETECTION UNAVAILABLE"
        )


if __name__ == "__main__":
    unittest.main()
