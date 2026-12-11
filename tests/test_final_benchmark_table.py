"""
Unit tests for scripts/generate_final_benchmark.py and outputs/final_benchmark.md
(Week 7 Task 7.5, Issue #176).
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

from generate_final_benchmark import (  # noqa: E402
    MODEL_ORDER,
    format_benchmark_markdown,
    run_final_benchmark,
)

EMOJI_PATTERN = re.compile(r"[\U00010000-\U0010ffff]|[\u2600-\u27BF]")


class TestFinalBenchmarkTable(unittest.TestCase):
    """Verifies table columns, all 4 models present, and zero-emoji compliance."""

    def test_format_benchmark_markdown_columns_models_and_zero_emoji(self) -> None:
        sample_results = {}
        for idx, model_name in enumerate(MODEL_ORDER):
            sample_results[model_name] = {
                "auroc_mean": 0.85 + idx * 0.01,
                "auroc_std": 0.02,
                "auprc_mean": 0.65 + idx * 0.01,
                "auprc_std": 0.03,
                "sensitivity": 0.70,
                "specificity": 0.85,
                "precision": 0.55,
                "f1": 0.62,
                "brier": 0.12,
                "calibrated": {
                    "threshold": 0.68,
                    "sensitivity": 0.45,
                    "specificity": 0.95,
                    "precision": 0.66,
                    "f1": 0.54,
                    "tp": 500,
                    "fp": 300,
                    "tn": 5870,
                    "fn": 654,
                },
            }
        metadata = {
            "n_rows": 7324,
            "n_patients": 52,
            "n_stays": 87,
            "n_positives": 1154,
            "positive_rate_pct": 15.76,
            "n_features": 28,
            "n_splits": 5,
            "target_specificity": 0.95,
        }

        md_text = format_benchmark_markdown(sample_results, metadata)
        for col in (
            "Model",
            "AUROC (Mean +/- Std)",
            "AUPRC (Mean +/- Std)",
            "Sensitivity",
            "Specificity",
            "Precision",
            "F1",
            "Brier",
            "Calibrated Threshold",
            "Cal. Sensitivity",
            "Cal. Specificity",
            "Cal. Precision",
            "Cal. F1",
        ):
            self.assertIn(col, md_text)

        for model_name in MODEL_ORDER:
            self.assertIn(model_name, md_text)

        self.assertIsNone(EMOJI_PATTERN.search(md_text))

    def test_end_to_end_generation_and_zero_emoji(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_md = Path(tmpdir) / "final_benchmark.md"
            code = run_final_benchmark(output_md=out_md, quiet=True)
            self.assertEqual(code, 0)
            self.assertTrue(out_md.is_file())

            content = out_md.read_text(encoding="utf-8")
            for model_name in MODEL_ORDER:
                self.assertIn(model_name, content)
            self.assertIsNone(EMOJI_PATTERN.search(content))

    def test_committed_final_benchmark_valid(self) -> None:
        committed = PROJECT_ROOT / "outputs" / "final_benchmark.md"
        self.assertTrue(committed.is_file(), "outputs/final_benchmark.md must exist")
        content = committed.read_text(encoding="utf-8")
        for model_name in MODEL_ORDER:
            self.assertIn(model_name, content)
        for required_header in ("AUROC", "AUPRC", "Sensitivity", "Specificity", "Precision", "F1", "Brier", "Calibrated Threshold"):
            self.assertIn(required_header, content)
        self.assertIsNone(EMOJI_PATTERN.search(content))


if __name__ == "__main__":
    unittest.main()
