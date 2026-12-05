"""
Unit tests verifying completeness and compliance of docs/data_dictionary.md.

Checks:
- docs/data_dictionary.md exists and is non-empty
- Every column in outputs/processed_mimic_cohort.csv is documented
- Every column in outputs/respiratory_cohort.csv is documented
- All 7 required clinical groups are present
- Zero emojis and zero personal role labels are present
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_quality_checks import EMOJI_PATTERN

DATA_DICTIONARY_PATH = PROJECT_ROOT / "docs" / "data_dictionary.md"
PROCESSED_COHORT_PATH = PROJECT_ROOT / "outputs" / "processed_mimic_cohort.csv"
RESPIRATORY_COHORT_PATH = PROJECT_ROOT / "outputs" / "respiratory_cohort.csv"


class TestDataDictionary(unittest.TestCase):
    """Test suite validating docs/data_dictionary.md coverage and standards."""

    @classmethod
    def setUpClass(cls) -> None:
        if not DATA_DICTIONARY_PATH.is_file():
            raise FileNotFoundError(f"Missing data dictionary at {DATA_DICTIONARY_PATH}")
        cls.content = DATA_DICTIONARY_PATH.read_text(encoding="utf-8")

    def test_required_group_headings_present(self) -> None:
        """Verifies all 7 clinical variable groups are documented."""
        expected_sections = [
            "Identifiers & Temporal Coordinates",
            "Vital Signs & Hemodynamics",
            "Ventilator Settings & Lung Mechanics",
            "Arterial Blood Gas Laboratories",
            "Derived Physiological Indices",
            "Patient Demographics, Comorbidity Flags & Cohort Labels",
            "Deterioration Target Labels & Component Flags",
        ]
        for section in expected_sections:
            self.assertIn(section, self.content, f"Missing group heading: {section}")

    def test_all_processed_cohort_columns_documented(self) -> None:
        """Verifies every column in outputs/processed_mimic_cohort.csv is documented."""
        if not PROCESSED_COHORT_PATH.is_file():
            self.skipTest(f"Processed cohort CSV not found at {PROCESSED_COHORT_PATH}")

        df = pd.read_csv(PROCESSED_COHORT_PATH, nrows=1)
        missing = [
            col for col in df.columns
            if f"`{col}`" not in self.content
        ]
        self.assertEqual(
            missing,
            [],
            f"Columns from processed_mimic_cohort.csv missing in docs/data_dictionary.md: {missing}",
        )

    def test_all_respiratory_cohort_columns_documented(self) -> None:
        """Verifies every column in outputs/respiratory_cohort.csv is documented."""
        if not RESPIRATORY_COHORT_PATH.is_file():
            self.skipTest(f"Respiratory cohort CSV not found at {RESPIRATORY_COHORT_PATH}")

        df = pd.read_csv(RESPIRATORY_COHORT_PATH, nrows=1)
        missing = [
            col for col in df.columns
            if f"`{col}`" not in self.content
        ]
        self.assertEqual(
            missing,
            [],
            f"Columns from respiratory_cohort.csv missing in docs/data_dictionary.md: {missing}",
        )

    def test_zero_emojis_and_zero_personal_role_labels(self) -> None:
        """Enforces zero-emoji policy and ensures no personal handles or role names appear."""
        emoji_matches = EMOJI_PATTERN.findall(self.content)
        self.assertEqual(emoji_matches, [], f"Emoji violations found: {emoji_matches}")

        forbidden_tokens = [
            r"@bhashinimanju640-star",
            r"@ithyaash3090",
            r"\bmanju\b",
            r"\bthiyaa\b",
            r"\bmithun\b",
            r"\bithyaash\b",
            r"\bassignee\b",
        ]
        for pattern in forbidden_tokens:
            self.assertIsNone(
                re.search(pattern, self.content, flags=re.IGNORECASE),
                f"Forbidden personal/role label matched pattern: {pattern}",
            )


if __name__ == "__main__":
    unittest.main()
