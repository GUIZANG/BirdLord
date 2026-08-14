from __future__ import annotations

import sys
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "data" / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from clean_data import extract_fields
from data_quality import assess_record_quality


class DataCleaningTests(unittest.TestCase):
    def test_feeding_location_is_not_diet_or_conservation(self):
        fields = extract_fields(
            "It feeds mainly on the ground, but flies up into trees if threatened."
        )
        self.assertEqual(fields["diet"], "")
        self.assertEqual(fields["conservation"], "")

    def test_real_food_and_threat_are_recognised(self):
        fields = extract_fields(
            "It feeds on seeds and fruit. It is threatened by habitat loss."
        )
        self.assertEqual(fields["diet"], "It feeds on seeds and fruit.")
        self.assertEqual(fields["conservation"], "It is threatened by habitat loss.")

    def test_bird_of_prey_is_not_diet(self):
        fields = extract_fields("It is a bird of prey in the Accipitridae family.")
        self.assertEqual(fields["diet"], "")

    def test_nectar_site_without_eating_is_not_diet(self):
        fields = extract_fields(
            "Ornamental plants provided expanded nectar and nesting sites."
        )
        self.assertEqual(fields["diet"], "")

    def test_fishing_behavior_alone_is_not_diet(self):
        fields = extract_fields("It uses its wings to form a canopy when fishing.")
        self.assertEqual(fields["diet"], "")

    def test_keyword_extracted_field_requires_review(self):
        quality = assess_record_quality(
            {"description": "A sufficiently long description about a test bird that is used only for testing the quality rules.",
             "habitat": "It lives in forests.", "behavior": "", "diet": "",
             "distribution": "", "conservation": ""},
            {"description": "direct_source", "habitat": "keyword_extraction"},
        )
        self.assertTrue(quality["review_required"])
        self.assertIn("keyword_extracted:habitat", quality["warnings"])


if __name__ == "__main__":
    unittest.main()
