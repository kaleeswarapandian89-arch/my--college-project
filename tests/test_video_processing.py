import unittest
from unittest.mock import patch

import numpy as np

from preprocessing.video_processing import extract_video_frames


class VideoFrameSamplingTests(unittest.TestCase):
    def test_samples_representative_frames_across_the_full_clip(self):
        import cv2

        class Capture:
            def __init__(self):
                self.position = 0
                self.positions = []
                self.released = False

            def isOpened(self):
                return True

            def get(self, property_id):
                if property_id == cv2.CAP_PROP_FPS:
                    return 1
                if property_id == cv2.CAP_PROP_FRAME_COUNT:
                    return 120
                raise AssertionError(f"Unexpected video property: {property_id}")

            def set(self, property_id, value):
                self.assert_position_property(property_id)
                self.position = int(value)
                self.positions.append(self.position)
                return True

            @staticmethod
            def assert_position_property(property_id):
                if property_id != cv2.CAP_PROP_POS_FRAMES:
                    raise AssertionError(f"Unexpected seek property: {property_id}")

            def read(self):
                frame = np.full((2, 2, 3), self.position, dtype=np.uint8)
                return True, frame

            def release(self):
                self.released = True

        capture = Capture()
        with patch("preprocessing.video_processing.cv2.VideoCapture", return_value=capture):
            report = extract_video_frames("clip.mp4", interval_seconds=1, max_frames=60)

        self.assertEqual(len(report["sampled_frames"]), 60)
        self.assertEqual(capture.positions[0], 0)
        self.assertEqual(capture.positions[-1], 119)
        self.assertTrue(capture.released)


if __name__ == "__main__":
    unittest.main()
