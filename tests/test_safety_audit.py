"""
Unit tests for scripts/generate_safety_audit.py and outputs/safety_audit.md
(Week 8 Task 8.9, Issue #207).
"""

import re
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from generate_safety_audit import (  # noqa: E402
    run_safety_audit,
    run_synthetic_stress_audit,
    summarize_audit_constraints,
)

EMOJI_PATTERN = re.compile(r"[\U00010000-\U0010ffff]|[\u2600-\u27BF]")


class TestSafetyAudit(unittest.TestCase):
    """Validates bounded controller safety audit, report generation, and zero-emoji compliance."""

    def test_synthetic_stress_audit_zero_violations(self) -> None:
        records = run_synthetic_stress_audit()
        self.assertGreaterEqual(len(records), 6)
        summary = summarize_audit_constraints(records)
        for item in summary:
            self.assertEqual(item["violations"], 0, f"Unexpected violation in {item['constraint']}")
            self.assertEqual(item["status"], "PASS")

    def test_end_to_end_report_generation_and_zero_emoji(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_md = Path(tmpdir) / "safety_audit.md"
            code = run_safety_audit(output_md=out_md, quiet=True)
            self.assertEqual(code, 0)
            self.assertTrue(out_md.is_file())

            content = out_md.read_text(encoding="utf-8")
            for required in (
                "Plateau Pressure <= 30 cmH2O",
                "Driving Pressure <= 14 cmH2O",
                "Tidal Volume 4-8 mL/kg PBW",
                "|Delta PEEP| <= 2.0 cmH2O",
                "|Delta FiO2| <= 0.10",
                "PASS (Zero Violations)",
            ):
                self.assertIn(required, content)
            self.assertIsNone(EMOJI_PATTERN.search(content))

    def test_committed_safety_audit_report_valid(self) -> None:
        committed = PROJECT_ROOT / "outputs" / "safety_audit.md"
        self.assertTrue(committed.is_file(), "outputs/safety_audit.md must exist")
        content = committed.read_text(encoding="utf-8")
        self.assertIn("PASS (Zero Violations)", content)
        self.assertIsNone(EMOJI_PATTERN.search(content))


if __name__ == "__main__":
    unittest.main()
