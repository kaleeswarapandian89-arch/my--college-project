import unittest
from unittest.mock import Mock, patch

import numpy as np

import stall_video_detection


class StallVideoDetectionTests(unittest.TestCase):
    def test_samples_two_seconds_at_eight_frames_per_second(self):
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.side_effect = [30.0, 300.0]

        with patch.object(
            stall_video_detection.cv2,
            "VideoCapture",
            return_value=capture,
        ):
            indices = stall_video_detection._sample_frame_indices("sample.mp4")

        self.assertEqual(len(indices), 16)
        self.assertEqual(indices[0], 0)
        self.assertEqual(indices[-1], 56)

    def test_rejects_clip_with_fewer_than_two_samples(self):
        capture = Mock()
        capture.isOpened.return_value = True
        capture.get.side_effect = [30.0, 3.0]

        with (
            patch.object(
                stall_video_detection.cv2,
                "VideoCapture",
                return_value=capture,
            ),
            self.assertRaisesRegex(ValueError, "at least two sampled video frames"),
        ):
            stall_video_detection._sample_frame_indices("short.mp4")

    def test_returns_stall_score_as_real_likeness_percentile(self):
        detector = Mock()
        detector.inference.return_value = {
            "final_score": np.asarray([0.38], dtype=np.float32)
        }

        with (
            patch.object(
                stall_video_detection,
                "_sample_frame_indices",
                return_value=list(range(16)),
            ),
            patch.object(
                stall_video_detection,
                "_load_detector",
                return_value=detector,
            ),
        ):
            result = stall_video_detection.analyse_video_with_stall("sample.mp4")

        self.assertEqual(result["prediction"], "fake")
        self.assertEqual(result["real_likeness_percentile"], 38.0)
        self.assertEqual(result["frames_analysed"], 16)
        detector.inference.assert_called_once_with(
            "sample.mp4",
            frame_indices=list(range(16)),
        )


if __name__ == "__main__":
    unittest.main()
