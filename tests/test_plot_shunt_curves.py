"""
Unit tests for scripts/plot_shunt_curves.py (Week 9 Task 9.5, Issue #225).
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

from plot_shunt_curves import (  # noqa: E402
    DEFAULT_SHUNT_FRACTIONS,
    compute_shunt_response_curves,
    render_shunt_curves,
    run_shunt_curves,
)


class TestPlotShuntCurves(unittest.TestCase):
    """Tests Berggren shunt oxygenation monotonicity and PNG export."""

    def test_shunt_oxygenation_monotonicity(self) -> None:
        df = compute_shunt_response_curves()
        self.assertEqual(set(df["shunt_fraction"].unique()), set(DEFAULT_SHUNT_FRACTIONS))

        # For each shunt level, CaO2, SpO2, and PaO2 must be non-decreasing with FiO2
        for qs_qt in DEFAULT_SHUNT_FRACTIONS:
            sub = df[df["shunt_fraction"] == qs_qt].sort_values("fio2")
            self.assertTrue((sub["ca_o2"].diff().dropna() >= 0).all())
            self.assertTrue((sub["spo2"].diff().dropna() >= 0).all())
            self.assertTrue((sub["pao2"].diff().dropna() >= 0).all())

        # At fixed FiO2 = 1.00, higher shunt fraction yields strictly lower CaO2 and non-increasing PaO2
        at_high_fio2 = df[df["fio2"] == df["fio2"].max()].sort_values("shunt_fraction")
        self.assertTrue((at_high_fio2["ca_o2"].diff().dropna() < 0).all())
        self.assertTrue((at_high_fio2["pao2"].diff().dropna() <= 0).all())

        # At baseline FiO2 = 0.21 (before hemoglobin saturation plateau), PaO2 & SpO2 strictly decrease
        at_low_fio2 = df[df["fio2"] == df["fio2"].min()].sort_values("shunt_fraction")
        self.assertTrue((at_low_fio2["pao2"].diff().dropna() < 0).all())
        self.assertTrue((at_low_fio2["spo2"].diff().dropna() < 0).all())

    def test_render_png_and_close_figures(self) -> None:
        df = compute_shunt_response_curves()
        with tempfile.TemporaryDirectory() as tmpdir:
            out_png = Path(tmpdir) / "berggren_shunt_curves.png"
            saved = render_shunt_curves(df, out_png, dpi=150)
            self.assertTrue(saved.is_file())
            self.assertGreater(saved.stat().st_size, 1000)
            self.assertEqual(plt.get_fignums(), [])

    def test_end_to_end_cli_runner(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_png = Path(tmpdir) / "cli_shunt.png"
            code = run_shunt_curves(output_png=out_png, dpi=120, quiet=True)
            self.assertEqual(code, 0)
            self.assertTrue(out_png.is_file())
            self.assertEqual(plt.get_fignums(), [])


if __name__ == "__main__":
    unittest.main()
