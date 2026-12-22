import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import app as deepguard


class AppRouteTests(unittest.TestCase):
    def setUp(self):
        self.upload_dir = tempfile.TemporaryDirectory()
        self.original_upload_folder = deepguard.UPLOAD_FOLDER
        deepguard.UPLOAD_FOLDER = Path(self.upload_dir.name)
        deepguard.app.config["TESTING"] = True
        self.client = deepguard.app.test_client()

    def tearDown(self):
        deepguard.UPLOAD_FOLDER = self.original_upload_folder
        deepguard.app.config["TESTING"] = False
        self.upload_dir.cleanup()

    def test_home_includes_upload_and_model_status(self):
        response = self.client.get("/")

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Drop files to begin", response.data)
        self.assertIn(b"Model readiness", response.data)
        self.assertIn(b"Private by design", response.data)

    def test_batch_summary_groups_ai_real_and_unclassified_files(self):
        with deepguard.app.test_request_context("/"):
            response, status = deepguard._render_page(
                results=[
                    {
                        "filename": "synthetic.png",
                        "report": {"decision": "AI-GENERATED IMAGE"},
                    },
                    {
                        "filename": "voice.wav",
                        "report": {"decision": "REAL AUDIO"},
                    },
                    {
                        "filename": "uncertain.mp4",
                        "report": {"decision": "UNVERIFIED VIDEO"},
                    },
                    {
                        "filename": "broken.mp4",
                        "report": None,
                    },
                ]
            )

        self.assertEqual(status, 200)
        body = response.encode()
        ai_group = body.index(b'id="ai-generated-list"')
        real_group = body.index(b'id="real-list"')
        unverified_group = body.index(b'id="unverified-list"')
        unclassified_group = body.index(b'id="unclassified-list"')
        self.assertLess(ai_group, body.index(b"synthetic.png", ai_group))
        self.assertLess(real_group, body.index(b"voice.wav", real_group))
        self.assertLess(
            unverified_group,
            body.index(b"uncertain.mp4", unverified_group),
        )
        self.assertLess(
            unclassified_group,
            body.index(b"broken.mp4", unclassified_group),
        )

    def test_missing_models_show_download_instructions(self):
        with (
            patch.object(deepguard, "has_model", return_value=False),
            patch.object(deepguard, "has_custom_model", return_value=False),
        ):
            response = self.client.get("/")

        self.assertIn(b"DOWNLOAD REQUIRED", response.data)
        self.assertIn(b"python download_models.py", response.data)

    def test_batch_continues_and_removes_temporary_files(self):
        def fake_inference(modality, file_path):
            self.assertEqual(modality, "image")
            self.assertTrue(file_path.is_file())
            if file_path.suffix == ".png":
                raise ValueError("intentional test failure")
            return {
                "prediction": "real",
                "scores": {"real": 99, "fake": 1},
            }

        with patch.object(deepguard, "_run_inference", side_effect=fake_inference):
            response = self.client.post(
                "/",
                data={
                    "modality": "image",
                    "media": [
                        (io.BytesIO(b"first"), "first.png"),
                        (io.BytesIO(b"second"), "second.jpg"),
                    ],
                },
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"first.png", response.data)
        self.assertIn(b"second.jpg", response.data)
        self.assertIn(b"intentional test failure", response.data)
        self.assertIn(b"COMPLETE", response.data)
        self.assertIn(b"Analysis report", response.data)
        self.assertIn(b"REAL IMAGE", response.data)
        self.assertIn(b"Top-class score (uncalibrated)", response.data)
        self.assertEqual(list(Path(self.upload_dir.name).iterdir()), [])

    def test_missing_model_is_reported_without_loading_model_runtime(self):
        with patch.object(deepguard, "has_model", return_value=False):
            response = self.client.post(
                "/",
                data={
                    "modality": "image",
                    "media": (io.BytesIO(b"image"), "sample.png"),
                },
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"The image model is not installed", response.data)
        self.assertIn(b"View model setup steps", response.data)
        self.assertEqual(list(Path(self.upload_dir.name).iterdir()), [])

    def test_unsupported_file_type_is_reported(self):
        with patch.object(deepguard, "_run_inference") as inference:
            response = self.client.post(
                "/",
                data={
                    "modality": "image",
                    "media": (io.BytesIO(b"not an image"), "sample.exe"),
                },
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"file type is not supported", response.data)
        inference.assert_not_called()
        self.assertEqual(list(Path(self.upload_dir.name).iterdir()), [])

    def test_report_includes_model_confidence(self):
        report = deepguard._format_report(
            "audio",
            {
                "prediction": "fake",
                "real_score": 30,
                "fake_score": 70,
                "confidence": 70,
            },
        )

        self.assertEqual(report["confidence"], 70)

    def test_image_report_explains_fake_prediction(self):
        report = deepguard._format_report(
            "image",
            {
                "prediction": "fake",
                "scores": {"real": 20, "fake": 80},
            },
        )

        self.assertEqual(
            report["decision"],
            "AI-GENERATED IMAGE",
        )

    def test_uncertain_image_report_is_unverified_and_warns(self):
        report = deepguard._format_report(
            "image",
            {
                "prediction": "uncertain",
                "scores": {"real": 52, "fake": 48},
                "confidence": 52,
            },
        )

        self.assertEqual(report["decision"], "UNVERIFIED IMAGE")
        self.assertTrue(report["warning"])

    def test_audio_report_explains_real_prediction(self):
        report = deepguard._format_report(
            "audio",
            {
                "prediction": "real",
                "real_score": 80,
                "fake_score": 20,
            },
        )

        self.assertEqual(report["decision"], "REAL AUDIO")

    def test_audio_prediction_abstains_when_top_score_is_low(self):
        from detection import audio_detection

        audio_path = Path(self.upload_dir.name) / "silent.wav"
        audio_path.touch()
        with (
            patch.object(
                audio_detection,
                "load_audio_model",
                return_value=("custom", object(), None),
            ),
            patch.object(
                audio_detection,
                "_predict_custom_audio",
                return_value=(0.52, 0.48),
            ),
        ):
            result = audio_detection.predict_audio(audio_path)

        self.assertEqual(result["prediction"], "uncertain")
        self.assertIn("unverified", result["note"])

    def test_video_without_stall_is_unverified(self):
        report = deepguard._format_report(
            "video",
            {
                "prediction": "uncertain",
                "assessment": "INCONCLUSIVE",
                "average_real_score": 45,
                "average_fake_score": 55,
                "frames_analysed": 2,
                "flagged_frames": [],
            },
        )

        self.assertEqual(
            report["decision"],
            "UNVERIFIED VIDEO",
        )
        self.assertEqual(report["primary_decision"], "UNVERIFIED VIDEO")

    def test_video_report_shows_stall_second_opinion_and_disagreement(self):
        report = deepguard._format_report(
            "video",
            {
                "prediction": "real",
                "assessment": "MORE CONSISTENT WITH REAL",
                "average_real_score": 77,
                "average_fake_score": 23,
                "frames_analysed": 4,
                "flagged_frames": [],
                "second_opinion": {
                    "prediction": "fake",
                    "real_likeness_percentile": 38,
                    "frames_analysed": 16,
                },
            },
        )

        self.assertEqual(report["decision"], "UNVERIFIED VIDEO")
        self.assertEqual(report["primary_decision"], "REAL VIDEO")
        self.assertEqual(
            report["second_opinion"]["decision"],
            "AI-GENERATED VIDEO",
        )
        self.assertFalse(report["second_opinion"]["agrees_with_primary"])
        self.assertEqual(
            report["second_opinion"]["real_likeness_percentile"],
            38,
        )

    def test_video_agreement_keeps_the_binary_prediction(self):
        report = deepguard._format_report(
            "video",
            {
                "prediction": "real",
                "assessment": "MORE CONSISTENT WITH REAL",
                "average_real_score": 77,
                "average_fake_score": 23,
                "frames_analysed": 4,
                "flagged_frames": [],
                "second_opinion": {
                    "prediction": "real",
                    "real_likeness_percentile": 72,
                    "frames_analysed": 16,
                },
            },
        )

        self.assertEqual(report["decision"], "REAL VIDEO")
        self.assertTrue(report["second_opinion"]["agrees_with_primary"])

    def test_video_uses_full_frames_and_consensus_not_a_single_real_frame(self):
        import numpy as np

        from preprocessing.detection import video_detection

        frame_predictions = [
            {
                "prediction": "fake",
                "scores": {"real": 10, "fake": 90},
                "confidence": 90,
                "face_cropped": False,
            },
            {
                "prediction": "fake",
                "scores": {"real": 10, "fake": 90},
                "confidence": 90,
                "face_cropped": False,
            },
            {
                "prediction": "real",
                "scores": {"real": 90, "fake": 10},
                "confidence": 90,
                "face_cropped": False,
            },
        ]
        video_data = {
            "duration": 3.0,
            "sampled_frames": [
                {"timestamp": float(index), "frame": np.zeros((8, 8, 3), dtype=np.uint8)}
                for index in range(3)
            ],
        }
        with (
            patch.object(video_detection, "extract_video_frames", return_value=video_data),
            patch.object(video_detection, "predict_pil_image", side_effect=frame_predictions),
            patch.object(
                video_detection,
                "stall_model_status",
                return_value={"ready": False, "detail": "not installed"},
            ),
        ):
            result = video_detection.analyse_video("sample.mp4")

        self.assertEqual(result["prediction"], "fake")
        self.assertEqual(result["frames_analysed"], 3)
        self.assertEqual(result["confidence"], 66.67)
        self.assertIn("overall video verdict remains unverified", result["note"])

    def test_video_note_discloses_ai_video_detection_limit(self):
        import numpy as np

        from preprocessing.detection import video_detection

        with (
            patch.object(
                video_detection,
                "extract_video_frames",
                return_value={
                    "duration": 1.0,
                    "sampled_frames": [
                        {"timestamp": 0.0, "frame": np.zeros((8, 8, 3), dtype=np.uint8)}
                    ],
                },
            ),
            patch.object(
                video_detection,
                "predict_pil_image",
                return_value={
                    "prediction": "real",
                    "scores": {"real": 80, "fake": 20},
                    "confidence": 80,
                    "face_cropped": True,
                },
            ),
        ):
            report = video_detection.analyse_video("sample.mp4")

        self.assertIn("not a dedicated temporal video detector", report["note"])
        self.assertIn("overall video verdict remains unverified", report["note"])

    def test_face_crop_falls_back_when_opencv_lacks_haar_api(self):
        import cv2
        from PIL import Image

        from predict_image import extract_largest_face

        image = Image.new("RGB", (20, 20))
        with patch.object(cv2, "CascadeClassifier", None, create=True):
            analyzed_image, face_cropped = extract_largest_face(image)

        self.assertEqual(analyzed_image.size, image.size)
        self.assertFalse(face_cropped)

    def test_pretrained_image_prediction_uses_full_image(self):
        from types import SimpleNamespace

        import torch
        from PIL import Image

        import predict_image

        class Processor:
            def __init__(self):
                self.image_size = None

            def __call__(self, images, return_tensors):
                self.image_size = images.size
                return {"pixel_values": torch.zeros((1, 3, 224, 224))}

        class Model:
            def __call__(self, **_inputs):
                return SimpleNamespace(logits=torch.tensor([[-2.0, 2.0]]))

        processor = Processor()
        with (
            patch.object(
                predict_image,
                "load_model",
                return_value=(
                    "pretrained",
                    Model(),
                    processor,
                    {0: "fake", 1: "real"},
                ),
            ),
            patch.object(
                predict_image,
                "extract_largest_face",
                side_effect=AssertionError("image inference must not crop faces"),
            ),
        ):
            result = predict_image.predict_pil_image(Image.new("RGB", (640, 480)))

        self.assertEqual(processor.image_size, (640, 480))
        self.assertEqual(result["prediction"], "real")
        self.assertFalse(result["face_cropped"])

    def test_image_prediction_abstains_when_top_score_is_low(self):
        from types import SimpleNamespace

        import torch
        from PIL import Image

        import predict_image

        class Processor:
            def __call__(self, images, return_tensors):
                return {"pixel_values": torch.zeros((1, 3, 224, 224))}

        class Model:
            def __call__(self, **_inputs):
                return SimpleNamespace(logits=torch.tensor([[0.1, 0.0]]))

        with patch.object(
            predict_image,
            "load_model",
            return_value=(
                "pretrained",
                Model(),
                Processor(),
                {0: "fake", 1: "real"},
            ),
        ):
            result = predict_image.predict_pil_image(Image.new("RGB", (32, 32)))

        self.assertEqual(result["prediction"], "uncertain")
        self.assertLess(result["confidence"], 65)


if __name__ == "__main__":
    unittest.main()
