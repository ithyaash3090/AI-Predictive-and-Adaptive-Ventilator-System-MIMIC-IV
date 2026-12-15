"""
Unit tests for scripts/plot_controller_steps.py (Week 8 Task 8.5, Issue #203).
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

from plot_controller_steps import (  # noqa: E402
    clamp_step_change,
    render_controller_step_trajectories,
    run_controller_steps,
    simulate_hypoxemic_episode,
)
from src.adaptive.controller import SafetyConstraints  # noqa: E402


class TestPlotControllerSteps(unittest.TestCase):
    """Tests rate-of-change clamping, trajectory simulation, and PNG export."""

    def test_clamp_step_change_respects_bounds(self) -> None:
        self.assertAlmostEqual(clamp_step_change(6.0, 14.0, max_step=2.0, min_bound=5.0, max_bound=20.0), 8.0)
        self.assertAlmostEqual(clamp_step_change(14.0, 5.0, max_step=2.0, min_bound=5.0, max_bound=20.0), 12.0)
        self.assertAlmostEqual(clamp_step_change(0.40, 0.90, max_step=0.10, min_bound=0.21, max_bound=1.00), 0.50)
        self.assertAlmostEqual(clamp_step_change(0.95, 1.20, max_step=0.10, min_bound=0.21, max_bound=1.00), 1.00)

    def test_simulate_hypoxemic_episode_enforces_rate_limits(self) -> None:
        constraints = SafetyConstraints()
        df = simulate_hypoxemic_episode(constraints=constraints)
        self.assertEqual(len(df), 12)
        self.assertTrue((df["bounded_delta_peep"].abs() <= constraints.max_peep_step + 1e-9).all())
        self.assertTrue((df["bounded_delta_fio2"].abs() <= constraints.max_fio2_step + 1e-9).all())
        # Verify unconstrained episode actually contains larger jumps than the safety limits
        self.assertGreater(float(df["unconstrained_delta_peep"].abs().max()), constraints.max_peep_step)
        self.assertGreater(float(df["unconstrained_delta_fio2"].abs().max()), constraints.max_fio2_step)

    def test_render_png_and_close_figures(self) -> None:
        constraints = SafetyConstraints()
        df = simulate_hypoxemic_episode(constraints=constraints)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_png = Path(tmpdir) / "controller_step_trajectories.png"
            saved = render_controller_step_trajectories(df, out_png, constraints=constraints, dpi=150)
            self.assertTrue(saved.is_file())
            self.assertGreater(saved.stat().st_size, 1000)
            self.assertEqual(plt.get_fignums(), [])

    def test_end_to_end_cli_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_png = Path(tmpdir) / "cli_steps.png"
            code = run_controller_steps(output_png=out_png, dpi=120, quiet=True)
            self.assertEqual(code, 0)
            self.assertTrue(out_png.is_file())
            self.assertEqual(plt.get_fignums(), [])


if __name__ == "__main__":
    unittest.main()
