"""Pure review decisions and isolated threshold persistence regressions."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.core.review_threshold import DEFAULT, requires_human_review, validate_threshold
from backend.storage import review_settings


class ReviewThresholdTests(unittest.TestCase):
    def test_default_and_boundary_are_unchanged(self):
        self.assertEqual(DEFAULT, 0.75)
        self.assertTrue(requires_human_review(0.6, 0.75))
        self.assertFalse(requires_human_review(0.75, 0.75))
        self.assertFalse(requires_human_review(0.8, 0.75))

    def test_validation_rejects_bool_outside_range_and_non_numbers(self):
        for invalid in (True, False, -0.01, 1.01, "0.75", None, float("nan")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_threshold(invalid)

    def test_storage_defaults_when_no_file_or_invalid_file(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "review_threshold.json"
            with patch.object(review_settings, "PATH", file):
                self.assertEqual(review_settings.get_threshold(), 0.75)
                file.write_text('{"threshold":true}')
                self.assertEqual(review_settings.get_threshold(), 0.75)
                file.write_text("invalid JSON")
                self.assertEqual(review_settings.get_threshold(), 0.75)

    def test_storage_writes_only_temporary_file_and_keeps_public_contract(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "review_threshold.json"
            with patch.object(review_settings, "PATH", file):
                self.assertEqual(review_settings.set_threshold(0.8), 0.8)
                self.assertEqual(json.loads(file.read_text()), {"threshold": 0.8})
                self.assertEqual(review_settings.get_threshold(), 0.8)
                self.assertFalse(file.with_suffix(".tmp").exists())


if __name__ == "__main__":
    unittest.main()
