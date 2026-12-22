import unittest

from detection.preprocessing.detection.multimodal_fusion import multimodal_fusion


class MultimodalFusionTests(unittest.TestCase):
    def test_requires_at_least_one_analysis_result(self):
        with self.assertRaisesRegex(ValueError, "No analysis results"):
            multimodal_fusion()

    def test_missing_sync_result_is_excluded(self):
        report = multimodal_fusion(image_fake_score=25)

        self.assertEqual(report["combined_fake_score"], 25)
        self.assertEqual(report["available_modalities"], ["image"])

    def test_explicit_sync_result_is_included(self):
        report = multimodal_fusion(image_fake_score=25, sync_issue=False)

        self.assertEqual(report["available_modalities"], ["image", "sync"])
        self.assertEqual(report["combined_fake_score"], 15.62)

    def test_sync_result_must_be_boolean(self):
        with self.assertRaisesRegex(ValueError, "sync_issue must be a boolean"):
            multimodal_fusion(sync_issue=0)


if __name__ == "__main__":
    unittest.main()
