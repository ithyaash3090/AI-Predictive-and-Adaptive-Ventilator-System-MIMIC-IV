"""
Unit tests for scripts/plot_ardsnet_table.py (Week 8 Task 8.1, Issue #199).
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from plot_ardsnet_table import (  # noqa: E402
    build_ardsnet_lower_peep_table,
    evaluate_pressure_safety_envelope,
    export_ardsnet_summary,
    render_ardsnet_titration_grid,
    run_ardsnet_table,
)
from src.adaptive.controller import SafetyConstraints  # noqa: E402


class TestPlotArdsnetTable(unittest.TestCase):
    """Tests ARDSNet titration table generation, safety envelope, and PNG/summary export."""

    def test_build_ardsnet_table_monotonic_and_safety_headroom(self) -> None:
        constraints = SafetyConstraints()
        steps = build_ardsnet_lower_peep_table(constraints=constraints)
        self.assertEqual(len(steps), 17)

        fio2_seq = [s["fio2"] for s in steps]
        peep_seq = [s["peep_cmh2o"] for s in steps]
        self.assertEqual(fio2_seq, sorted(fio2_seq))
        self.assertEqual(peep_seq, sorted(peep_seq))

        # At PEEP=18 cmH2O, Pplat<=30 restricts effective DP limit to 12.0 cmH2O (<14)
        step_13 = next(s for s in steps if s["peep_cmh2o"] == 18.0)
        self.assertAlmostEqual(step_13["pplat_headroom_dp_cmh2o"], 12.0, places=4)
        self.assertAlmostEqual(step_13["effective_dp_limit_cmh2o"], 12.0, places=4)

        # At PEEP=8 cmH2O, effective DP limit is capped at 14.0 cmH2O
        step_3 = next(s for s in steps if s["peep_cmh2o"] == 8.0)
        self.assertAlmostEqual(step_3["effective_dp_limit_cmh2o"], 14.0, places=4)

    def test_evaluate_pressure_safety_envelope(self) -> None:
        safe = evaluate_pressure_safety_envelope(peep_cmh2o=14.0, plateau_pressure_cmh2o=28.0)
        self.assertTrue(safe["all_safety_passed"])
        self.assertAlmostEqual(safe["driving_pressure_cmh2o"], 14.0, places=4)

        high_pplat = evaluate_pressure_safety_envelope(peep_cmh2o=18.0, plateau_pressure_cmh2o=31.0)
        self.assertFalse(high_pplat["plateau_safe"])
        self.assertFalse(high_pplat["all_safety_passed"])

        high_dp = evaluate_pressure_safety_envelope(peep_cmh2o=10.0, plateau_pressure_cmh2o=26.0)
        self.assertTrue(high_dp["plateau_safe"])
        self.assertFalse(high_dp["driving_pressure_safe"])
        self.assertFalse(high_dp["all_safety_passed"])

    def test_render_png_and_export_summaries(self) -> None:
        constraints = SafetyConstraints()
        steps = build_ardsnet_lower_peep_table(constraints=constraints)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            png_path = render_ardsnet_titration_grid(
                steps=steps,
                output_path=tmp / "ardsnet_titration_table.png",
                constraints=constraints,
                dpi=150,
            )
            json_path, md_path = export_ardsnet_summary(
                steps=steps,
                constraints=constraints,
                output_json=tmp / "ardsnet_summary.json",
                output_md=tmp / "ardsnet_report.md",
            )
            self.assertTrue(png_path.is_file())
            self.assertGreater(png_path.stat().st_size, 1000)
            self.assertEqual(plt.get_fignums(), [])

            loaded = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual(loaded["n_steps"], 17)
            self.assertEqual(loaded["safety_constraints"]["max_plateau_pressure_cmh2o"], 30.0)
            self.assertEqual(loaded["safety_constraints"]["max_driving_pressure_cmh2o"], 14.0)

            md_text = md_path.read_text(encoding="utf-8")
            self.assertIn("ARDSNet Lower-PEEP / FiO2 Titration Protocol Summary", md_text)
            self.assertIn("<= 30.0 cmH2O", md_text)
            self.assertIn("<= 14.0 cmH2O", md_text)

    def test_end_to_end_cli_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            code = run_ardsnet_table(
                output_png=tmp / "out.png",
                output_json=tmp / "out.json",
                output_md=tmp / "out.md",
                dpi=120,
                quiet=True,
            )
            self.assertEqual(code, 0)
            self.assertTrue((tmp / "out.png").is_file())
            self.assertTrue((tmp / "out.json").is_file())
            self.assertTrue((tmp / "out.md").is_file())


if __name__ == "__main__":
    unittest.main()
