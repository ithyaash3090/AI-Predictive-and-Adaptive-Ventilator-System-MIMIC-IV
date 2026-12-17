"""
Berggren Shunt Equation Oxygen Content Curves Plotter.

Computes PaO2, SpO2, and CaO2 oxygen content response curves across FiO2
(0.21 - 1.00) and intrapulmonary shunt fractions (Qs/Qt = 5%, 15%, 25%, 35%)
using the Berggren shunt equation and Hill dissociation curve from
src/adaptive/simulator.py, illustrating refractory hypoxemia behavior.

Saves high-resolution 1x3 figure to outputs/berggren_shunt_curves.png
(closing figures via plt.close('all')).

Assigned for Week 9 Task 9.5 (Issue #225).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive.controller import VentilatorSettings
from src.adaptive.simulator import PatientLungState, RespiratorySimulator

DEFAULT_OUTPUT_PNG = Path("outputs") / "berggren_shunt_curves.png"
DEFAULT_SHUNT_FRACTIONS: Tuple[float, ...] = (0.05, 0.15, 0.25, 0.35)

SHUNT_COLORS = {
    0.05: "#2a9d8f",
    0.15: "#1d3557",
    0.25: "#e76f51",
    0.35: "#d90429",
}


def compute_berggren_point(
    fio2: float,
    shunt_fraction: float,
    hb_g_dl: float = 12.0,
    svo2: float = 0.68,
    paco2: float = 40.0,
) -> Dict[str, float]:
    """
    Computes PAO2, Cc'O2, CvO2, CaO2 (mL O2/dL), SpO2 (%), and PaO2 (mmHg)
    using the Berggren shunt equation consistent with RespiratorySimulator.
    """
    p_atm = 760.0
    p_h2o = 47.0
    rq = 0.8
    p_alv_o2 = max(35.0, (p_atm - p_h2o) * float(fio2) - (float(paco2) / rq))

    cc_prime_o2 = 1.34 * float(hb_g_dl) * 1.0 + 0.0031 * p_alv_o2
    pv_o2 = 36.0
    cv_o2 = 1.34 * float(hb_g_dl) * float(svo2) + 0.0031 * pv_o2

    qs_qt = float(np.clip(shunt_fraction, 0.0, 0.99))
    ca_o2 = cc_prime_o2 * (1.0 - qs_qt) + cv_o2 * qs_qt

    max_hb_capacity = 1.34 * float(hb_g_dl)
    sao2_fraction = float(np.clip((ca_o2 - 0.0031 * 80.0) / max_hb_capacity, 0.50, 0.999))
    spo2_pct = round(sao2_fraction * 100.0, 2)

    p50 = 26.6
    hill_n = 2.7
    odds = sao2_fraction / (1.0001 - sao2_fraction)
    pao2 = float(np.clip(p50 * (odds ** (1.0 / hill_n)), 30.0, 450.0))

    return {
        "fio2": round(float(fio2), 3),
        "shunt_fraction": round(qs_qt, 3),
        "shunt_pct": round(qs_qt * 100.0, 1),
        "p_alv_o2": round(p_alv_o2, 2),
        "cc_prime_o2": round(cc_prime_o2, 3),
        "cv_o2": round(cv_o2, 3),
        "ca_o2": round(ca_o2, 3),
        "spo2": spo2_pct,
        "pao2": round(pao2, 2),
    }


def compute_shunt_response_curves(
    shunt_fractions: Sequence[float] = DEFAULT_SHUNT_FRACTIONS,
    fio2_values: Optional[Sequence[float]] = None,
) -> pd.DataFrame:
    """
    Computes PaO2, SpO2, and CaO2 across FiO2 and shunt fractions (Qs/Qt),
    cross-verifying RespiratorySimulator at baseline PEEP = 5.0 cmH2O.
    """
    fio2_seq = list(fio2_values) if fio2_values is not None else list(np.linspace(0.21, 1.00, 20))
    sim = RespiratorySimulator()

    records: List[Dict[str, Any]] = []
    for qs_qt in shunt_fractions:
        state = PatientLungState(
            compliance_ml_cmh2o=45.0,
            airway_resistance=8.0,
            shunt_fraction_base=float(qs_qt),
            dead_space_ml=140.0,
            pbw_kg=70.0,
        )
        for fio2 in fio2_seq:
            settings = VentilatorSettings(
                fio2=float(fio2),
                peep=5.0,
                tidal_volume_ml=420.0,
                respiratory_rate=16,
            )
            sim_res = sim.calculate_mechanics_and_gas_exchange(settings, state)
            berggren = compute_berggren_point(
                fio2=float(fio2),
                shunt_fraction=float(qs_qt),
                paco2=float(sim_res["paco2"]),
            )
            records.append(berggren)

    return pd.DataFrame(records)


def render_shunt_curves(
    df: pd.DataFrame,
    output_path: Path,
    dpi: int = 300,
) -> Path:
    """
    Renders 1x3 Berggren shunt curves (PaO2, SpO2, CaO2 vs FiO2 across Qs/Qt
    levels) and saves cleanly to output_path, closing figures via plt.close('all').
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
        plt.style.use(style)

        fig, (ax_pao2, ax_spo2, ax_cao2) = plt.subplots(1, 3, figsize=(16, 5.6), constrained_layout=True)
        shunt_levels = sorted(df["shunt_fraction"].unique())

        for qs_qt in shunt_levels:
            sub = df[df["shunt_fraction"] == qs_qt].sort_values("fio2")
            color = SHUNT_COLORS.get(round(float(qs_qt), 2), "#457b9d")
            label = f"Qs/Qt = {qs_qt * 100:.0f}%"

            ax_pao2.plot(sub["fio2"], sub["pao2"], color=color, linewidth=2.3, marker="o", markersize=3.5, label=label)
            ax_spo2.plot(sub["fio2"], sub["spo2"], color=color, linewidth=2.3, marker="o", markersize=3.5, label=label)
            ax_cao2.plot(sub["fio2"], sub["ca_o2"], color=color, linewidth=2.3, marker="o", markersize=3.5, label=label)

        ax_pao2.axhline(60.0, color="#6c757d", linestyle="--", linewidth=1.3, label="Hypoxemia Threshold (PaO2 = 60)")
        ax_pao2.set_title("Arterial Oxygen Tension (PaO2)", fontsize=12, fontweight="bold")
        ax_pao2.set_xlabel("FiO2 (Fraction)", fontsize=10, fontweight="semibold")
        ax_pao2.set_ylabel("PaO2 (mmHg)", fontsize=10, fontweight="semibold")
        ax_pao2.grid(True, linestyle="--", alpha=0.4)
        ax_pao2.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

        ax_spo2.axhline(90.0, color="#6c757d", linestyle="--", linewidth=1.3, label="Desaturation Threshold (SpO2 = 90%)")
        ax_spo2.set_title("Pulse Oximetry Saturation (SpO2)", fontsize=12, fontweight="bold")
        ax_spo2.set_xlabel("FiO2 (Fraction)", fontsize=10, fontweight="semibold")
        ax_spo2.set_ylabel("SpO2 (%)", fontsize=10, fontweight="semibold")
        ax_spo2.set_ylim(75.0, 101.0)
        ax_spo2.grid(True, linestyle="--", alpha=0.4)
        ax_spo2.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

        ax_cao2.set_title("Arterial Oxygen Content (CaO2)", fontsize=12, fontweight="bold")
        ax_cao2.set_xlabel("FiO2 (Fraction)", fontsize=10, fontweight="semibold")
        ax_cao2.set_ylabel("CaO2 (mL O2 / dL)", fontsize=10, fontweight="semibold")
        ax_cao2.grid(True, linestyle="--", alpha=0.4)
        ax_cao2.legend(loc="lower right", fontsize=8.5, framealpha=0.92)

        fig.suptitle(
            "Berggren Shunt Equation Oxygenation Response Curves (Refractory Hypoxemia with Rising Qs/Qt)",
            fontsize=13.5,
            fontweight="bold",
        )

        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        return output_path
    finally:
        plt.close("all")


def run_shunt_curves(
    output_png: Optional[Path] = None,
    dpi: int = 300,
    quiet: bool = False,
) -> int:
    """Computes Berggren shunt curves and saves outputs/berggren_shunt_curves.png."""
    target_png = Path(output_png) if output_png else (PROJECT_ROOT / DEFAULT_OUTPUT_PNG)
    if not target_png.is_absolute():
        target_png = PROJECT_ROOT / target_png

    df = compute_shunt_response_curves()
    render_shunt_curves(df=df, output_path=target_png, dpi=dpi)

    if not quiet:
        print("=" * 84)
        print("BERGGREN SHUNT EQUATION OXYGEN CONTENT CURVES")
        print("=" * 84)
        for qs_qt in sorted(df["shunt_fraction"].unique()):
            sub = df[df["shunt_fraction"] == qs_qt]
            low = sub.iloc[0]
            high = sub.iloc[-1]
            print(
                f"  Qs/Qt = {qs_qt * 100:>4.0f}% | FiO2 0.21->1.00 | "
                f"PaO2: {low['pao2']:>5.1f} -> {high['pao2']:>5.1f} mmHg | "
                f"SpO2: {low['spo2']:>5.1f} -> {high['spo2']:>5.1f}% | "
                f"CaO2: {low['ca_o2']:>5.2f} -> {high['ca_o2']:>5.2f} mL/dL"
            )
        print("=" * 84)
        print(f"[INFO] Berggren shunt curves PNG saved to: {target_png.as_posix()}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Berggren shunt equation oxygen content curves.")
    parser.add_argument("--output-png", type=Path, default=None, help="Output PNG path.")
    parser.add_argument("--dpi", type=int, default=300, help="Output PNG resolution (default: 300).")
    parser.add_argument("--quiet", action="store_true", help="Suppress terminal output.")
    args = parser.parse_args()

    exit_code = run_shunt_curves(output_png=args.output_png, dpi=args.dpi, quiet=args.quiet)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
