"""
Unit tests for scripts/plot_simulation_comparison.py (Week 9 Task 9.9, Issue #229).
"""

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

from plot_simulation_comparison import (  # noqa: E402
    extract_simulation_trajectories,
    render_simulation_comparison,
    run_simulation_comparison,
)
from src.adaptive.simulator import RespiratorySimulator  # noqa: E402


class TestPlotSimulationComparison(unittest.TestCase):
    """Tests 24h Fixed vs AI Adaptive comparison metrics and PNG export."""

    def test_extract_simulation_trajectories_and_metrics(self) -> None:
        sim = RespiratorySimulator()
        sim_res = sim.run_comparative_simulation(scenario="acute_lung_injury", total_steps=24)
        df, metrics = extract_simulation_trajectories(sim_res)

        self.assertEqual(len(df), 24)
        self.assertEqual(metrics["total_hours"], 24)

        f_m = metrics["fixed"]
        a_m = metrics["adaptive"]
        # Adaptive strategy should match or improve oxygenation and reduce lung strain vs fixed
        self.assertGreaterEqual(a_m["mean_spo2"], f_m["mean_spo2"])
        self.assertLessEqual(a_m["hypoxemic_hours_lt90"], f_m["hypoxemic_hours_lt90"])
        self.assertLessEqual(a_m["high_dp_hours_gt14"], f_m["high_dp_hours_gt14"])

    def test_render_png_and_close_figures(self) -> None:
        sim = RespiratorySimulator()
        sim_res = sim.run_comparative_simulation(scenario="acute_lung_injury", total_steps=24)
        df, metrics = extract_simulation_trajectories(sim_res)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_png = Path(tmpdir) / "simulation_comparison_24h.png"
            saved = render_simulation_comparison(df, metrics, out_png, dpi=150)
            self.assertTrue(saved.is_file())
            self.assertGreater(saved.stat().st_size, 1000)
            self.assertEqual(plt.get_fignums(), [])

    def test_end_to_end_cli_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_png = Path(tmpdir) / "cli_sim_24h.png"
            code = run_simulation_comparison(output_png=out_png, total_steps=24, dpi=120, quiet=True)
            self.assertEqual(code, 0)
            self.assertTrue(out_png.is_file())
            self.assertEqual(plt.get_fignums(), [])


if __name__ == "__main__":
    unittest.main()
