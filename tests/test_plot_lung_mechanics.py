"""
Unit tests for scripts/plot_lung_mechanics.py (Week 9 Task 9.1, Issue #221).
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

from plot_lung_mechanics import (  # noqa: E402
    LUNG_PROFILES,
    compute_peep_sweep,
    compute_tidal_volume_sweep,
    render_lung_mechanics_curves,
    run_lung_mechanics,
)


class TestPlotLungMechanics(unittest.TestCase):
    """Tests 2-compartment mechanics curve calculations and PNG export."""

    def test_tidal_volume_sweep_profiles_and_monotonicity(self) -> None:
        vt_df = compute_tidal_volume_sweep()
        self.assertEqual(set(vt_df["profile"].unique()), set(LUNG_PROFILES.keys()))

        for name in LUNG_PROFILES:
            sub = vt_df[vt_df["profile"] == name].sort_values("tidal_volume_ml")
            self.assertTrue((sub["driving_pressure"].diff().dropna() >= 0).all())
            self.assertTrue((sub["plateau_pressure"].diff().dropna() >= 0).all())

        # ARDS (low compliance) must yield higher driving pressure than Normal at equal Vt
        ards_dp = float(vt_df[(vt_df["profile"] == "ARDS") & (vt_df["tidal_volume_ml"] == 420.0)]["driving_pressure"].iloc[0])
        norm_dp = float(vt_df[(vt_df["profile"] == "Normal") & (vt_df["tidal_volume_ml"] == 420.0)]["driving_pressure"].iloc[0])
        self.assertGreater(ards_dp, norm_dp)

        # COPD (high airway resistance) must have larger resistive pressure (PIP - Pplat) than Normal
        copd_res = float(vt_df[vt_df["profile"] == "COPD"]["resistive_pressure"].iloc[0])
        norm_res = float(vt_df[vt_df["profile"] == "Normal"]["resistive_pressure"].iloc[0])
        self.assertGreater(copd_res, norm_res)

    def test_peep_sweep_curves(self) -> None:
        peep_df = compute_peep_sweep()
        self.assertEqual(set(peep_df["profile"].unique()), set(LUNG_PROFILES.keys()))
        for name in LUNG_PROFILES:
            sub = peep_df[peep_df["profile"] == name].sort_values("peep_cmh2o")
            self.assertTrue((sub["plateau_pressure"].diff().dropna() > 0).all())

    def test_render_png_and_close_figures(self) -> None:
        vt_df = compute_tidal_volume_sweep()
        peep_df = compute_peep_sweep()
        with tempfile.TemporaryDirectory() as tmpdir:
            out_png = Path(tmpdir) / "lung_mechanics_curves.png"
            saved = render_lung_mechanics_curves(vt_df, peep_df, out_png, dpi=150)
            self.assertTrue(saved.is_file())
            self.assertGreater(saved.stat().st_size, 1000)
            self.assertEqual(plt.get_fignums(), [])

    def test_end_to_end_cli_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_png = Path(tmpdir) / "cli_lung_mechanics.png"
            code = run_lung_mechanics(output_png=out_png, dpi=120, quiet=True)
            self.assertEqual(code, 0)
            self.assertTrue(out_png.is_file())
            self.assertEqual(plt.get_fignums(), [])


if __name__ == "__main__":
    unittest.main()
