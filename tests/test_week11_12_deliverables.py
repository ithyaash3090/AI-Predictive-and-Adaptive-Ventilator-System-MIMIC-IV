"""
Verification tests for Week 11 & Week 12 deliverables: documentation guides,
research paper sections, README compliance notices, and defense slide deck.
"""

from __future__ import annotations

import re
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EMOJI_PATTERN = re.compile(
    "[\U0001F300-\U0001FAFF\u2600-\u27BF\u2700-\u27BF]",
    flags=re.UNICODE,
)


class TestWeek11And12Deliverables(unittest.TestCase):
    """Verify required documentation, compliance notices, and zero-emoji rules."""

    def test_required_docs_exist_and_are_emoji_free(self):
        required_files = [
            PROJECT_ROOT / "docs" / "user_manual.md",
            PROJECT_ROOT / "docs" / "setup_guide.md",
            PROJECT_ROOT / "docs" / "presentation_slides.md",
            PROJECT_ROOT / "research_paper.md",
            PROJECT_ROOT / "README.md",
            PROJECT_ROOT / "INSTRUCTIONS.md",
        ]
        for path in required_files:
            self.assertTrue(path.is_file(), f"Missing required deliverable: {path}")
            text = path.read_text(encoding="utf-8")
            self.assertGreater(len(text.strip()), 200, f"Deliverable too short: {path}")
            self.assertEqual(EMOJI_PATTERN.findall(text), [], f"Emoji found in {path}")

    def test_readme_includes_physionet_license_and_doc_links(self):
        readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn("PhysioNet", readme)
        self.assertIn("docs/user_manual.md", readme)
        self.assertIn("docs/setup_guide.md", readme)
        self.assertIn("docs/presentation_slides.md", readme)

    def test_presentation_slides_cover_all_four_team_tracks(self):
        slides = (PROJECT_ROOT / "docs" / "presentation_slides.md").read_text(encoding="utf-8")
        for member in ["Manju", "Thiyaa", "Mithun", "Ithyaash"]:
            self.assertIn(member, slides)
        self.assertIn("Live Demonstration Runbook", slides)


if __name__ == "__main__":
    unittest.main()
