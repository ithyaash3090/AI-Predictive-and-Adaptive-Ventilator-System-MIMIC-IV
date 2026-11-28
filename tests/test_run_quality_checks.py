"""
Unit tests for the CI and pre-PR quality assurance check runner.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_quality_checks import (
    EMOJI_PATTERN,
    check_python_syntax,
    check_zero_emoji_compliance,
    check_verification_suites,
    check_performance_budget,
)


class TestRunQualityChecks(unittest.TestCase):
    """Test suite validating run_quality_checks.py subroutines."""

    def test_emoji_pattern_detection(self):
        """Verifies that EMOJI_PATTERN flags emojis and permits technical text."""
        test_emojis = ["\U0001F600", "\U0001F4CA", "\u26A0", "\u2705", "\U0001F680"]
        for char in test_emojis:
            self.assertTrue(
                bool(EMOJI_PATTERN.search(char)),
                f"Expected {char!r} to be detected as emoji"
            )

        clean_text = "MIMIC-IV Ventilator System: SpO2/FiO2 ratio = 250.5 (95% CI: [240, 260])"
        self.assertFalse(bool(EMOJI_PATTERN.search(clean_text)))

    def test_check_python_syntax(self):
        """Verifies that all repository Python files pass compilation syntax checks."""
        passed, msg = check_python_syntax()
        self.assertTrue(passed, f"Python syntax check failed: {msg}")

    def test_check_zero_emoji_compliance(self):
        """Verifies that the repository contains 0 emoji violations."""
        passed, msg = check_zero_emoji_compliance()
        self.assertTrue(passed, f"Zero emoji compliance failed: {msg}")

    def test_check_verification_suites(self):
        """Verifies that the multi-script verification suite executes successfully."""
        passed, msg = check_verification_suites()
        self.assertTrue(passed, f"Verification suites failed: {msg}")

    def test_check_performance_budget(self):
        """Verifies that the performance budget runner completes successfully."""
        passed, msg = check_performance_budget()
        self.assertTrue(passed, f"Performance budget check failed: {msg}")


if __name__ == "__main__":
    unittest.main()
