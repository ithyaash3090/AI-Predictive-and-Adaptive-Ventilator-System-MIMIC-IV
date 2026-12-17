"""
2-Compartment Lung Mechanics Response Curves Plotter.

Visualizes 2-compartment compliance and airway resistance response curves across
Normal, ARDS, and COPD lung profiles over:
1. Tidal Volume (Vt) sweeps (280 - 560 mL)
2. PEEP sweeps (5 - 20 cmH2O)

Plots alveolar/plateau pressure, peak inspiratory pressure (airway resistance),
and driving pressure response curves alongside ARDSNet safety limits
(Pplat <= 30 cmH2O, DeltaP <= 14 cmH2O), saving to
outputs/lung_mechanics_curves.png (closing figures via plt.close('all')).

Assigned for Week 9 Task 9.1 (Issue #221).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive.controller import SafetyConstraints, VentilatorSettings
from src.adaptive.simulator import PatientLungState, RespiratorySimulator

DEFAULT_OUTPUT_PNG = Path("outputs") / "lung_mechanics_curves.png"

LUNG_PROFILES: Dict[str, PatientLungState] = {
    "Normal": PatientLungState(
        compliance_ml_cmh2o=55.0,
        airway_resistance=7.0,
        shunt_fraction_base=0.10,
        dead_space_ml=140.0,
        pbw_kg=70.0,
    ),
    "ARDS": PatientLungState(
        compliance_ml_cmh2o=28.0,
        airway_resistance=10.0,
        shunt_fraction_base=0.32,
        dead_space_ml=180.0,
        pbw_kg=70.0,
    ),
    "COPD": PatientLungState(
        compliance_ml_cmh2o=65.0,
        airway_resistance=22.0,
        shunt_fraction_base=0.18,
        dead_space_ml=200.0,
        pbw_kg=70.0,
    ),
}

PROFILE_COLORS = {
    "Normal": "#2a9d8f",
    "ARDS": "#d90429",
    "COPD": "#1d3557",
}


def compute_tidal_volume_sweep(
    profiles: Optional[Mapping[str, PatientLungState]] = None,
    vt_values: Optional[Sequence[float]] = None,
    fixed_peep: float = 8.0,
    fixed_fio2: float = 0.50,
    fixed_rr: int = 18,
) -> pd.DataFrame:
    """
    Sweeps tidal volume (mL) at fixed PEEP across Normal, ARDS, and COPD profiles,
    computing alveolar/plateau pressure, driving pressure, and peak inspiratory pressure.
    """
    prof_map = profiles if profiles is not None else LUNG_PROFILES
    vt_seq = list(vt_values) if vt_values is not None else list(np.linspace(280.0, 560.0, 15))
    sim = RespiratorySimulator()

    records: List[Dict[str, Any]] = []
    for name, state in prof_map.items():
        for vt in vt_seq:
            settings = VentilatorSettings(
                fio2=fixed_fio2,
                peep=fixed_peep,
                tidal_volume_ml=float(vt),
                respiratory_rate=fixed_rr,
            )
            mech = sim.calculate_mechanics_and_gas_exchange(settings, state)
            # In a 2-compartment model under constant inspiratory flow, end-inspiratory
            # alveolar pressure equals plateau pressure, while peak pressure adds resistive drop.
            alveolar_p = float(mech["plateau_pressure"])
            records.append(
                {
                    "profile": name,
                    "tidal_volume_ml": round(float(vt), 1),
                    "vt_per_kg_pbw": float(mech["vt_per_kg_pbw"]),
                    "peep_cmh2o": float(fixed_peep),
                    "alveolar_pressure": alveolar_p,
                    "plateau_pressure": float(mech["plateau_pressure"]),
                    "driving_pressure": float(mech["driving_pressure"]),
                    "peak_insp_pressure": float(mech["peak_insp_pressure"]),
                    "resistive_pressure": round(float(mech["peak_insp_pressure"] - mech["plateau_pressure"]), 2),
                    "effective_compliance": float(mech["effective_compliance"]),
                }
            )
    return pd.DataFrame(records)


def compute_peep_sweep(
    profiles: Optional[Mapping[str, PatientLungState]] = None,
    peep_values: Optional[Sequence[float]] = None,
    fixed_vt_ml: float = 420.0,
    fixed_fio2: float = 0.50,
    fixed_rr: int = 18,
) -> pd.DataFrame:
    """
    Sweeps PEEP (cmH2O) at fixed tidal volume across Normal, ARDS, and COPD profiles,
    computing alveolar/plateau pressure, driving pressure, and effective compliance.
    """
    prof_map = profiles if profiles is not None else LUNG_PROFILES
    peep_seq = list(peep_values) if peep_values is not None else list(np.linspace(5.0, 20.0, 16))
    sim = RespiratorySimulator()

    records: List[Dict[str, Any]] = []
    for name, state in prof_map.items():
        for peep in peep_seq:
            settings = VentilatorSettings(
                fio2=fixed_fio2,
                peep=float(peep),
                tidal_volume_ml=fixed_vt_ml,
                respiratory_rate=fixed_rr,
            )
            mech = sim.calculate_mechanics_and_gas_exchange(settings, state)
            alveolar_p = float(mech["plateau_pressure"])
            records.append(
                {
                    "profile": name,
                    "peep_cmh2o": round(float(peep), 1),
                    "tidal_volume_ml": float(fixed_vt_ml),
                    "alveolar_pressure": alveolar_p,
                    "plateau_pressure": float(mech["plateau_pressure"]),
                    "driving_pressure": float(mech["driving_pressure"]),
                    "peak_insp_pressure": float(mech["peak_insp_pressure"]),
                    "effective_compliance": float(mech["effective_compliance"]),
                }
            )
    return pd.DataFrame(records)


def render_lung_mechanics_curves(
    vt_df: pd.DataFrame,
    peep_df: pd.DataFrame,
    output_path: Path,
    constraints: Optional[SafetyConstraints] = None,
    dpi: int = 300,
) -> Path:
    """
    Renders a 2x2 grid of 2-compartment compliance & resistance response curves
    over tidal volume and PEEP sweeps, saving to output_path and closing all
    figures via plt.close('all').
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    c = constraints or SafetyConstraints()

    try:
        style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
        plt.style.use(style)

        fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
        ax_vt_p, ax_vt_dp = axes[0, 0], axes[0, 1]
        ax_peep_p, ax_peep_dp = axes[1, 0], axes[1, 1]

        # 1. Vt sweep: Alveolar/Plateau Pressure & Peak Inspiratory Pressure (Resistance)
        for name in LUNG_PROFILES:
            sub = vt_df[vt_df["profile"] == name]
            if sub.empty:
                continue
            color = PROFILE_COLORS.get(name, "#457b9d")
            ax_vt_p.plot(
                sub["tidal_volume_ml"], sub["plateau_pressure"],
                color=color, linestyle="-", linewidth=2.3, marker="o", markersize=4,
                label=f"{name} Pplat / Palv",
            )
            ax_vt_p.plot(
                sub["tidal_volume_ml"], sub["peak_insp_pressure"],
                color=color, linestyle="--", linewidth=1.6, alpha=0.80,
                label=f"{name} PIP (w/ Resistance)",
            )
        ax_vt_p.axhline(c.max_plateau_pressure, color="#d90429", linestyle=":", linewidth=1.6, label=f"Pplat Limit ({c.max_plateau_pressure:.0f} cmH2O)")
        ax_vt_p.set_title("Tidal Volume Sweep: Alveolar/Plateau & Peak Pressure", fontsize=12, fontweight="bold")
        ax_vt_p.set_xlabel("Tidal Volume (mL)", fontsize=10, fontweight="semibold")
        ax_vt_p.set_ylabel("Airway / Alveolar Pressure (cmH2O)", fontsize=10, fontweight="semibold")
        ax_vt_p.grid(True, linestyle="--", alpha=0.4)
        ax_vt_p.legend(loc="upper left", fontsize=7.8, ncol=2, framealpha=0.92)

        # 2. Vt sweep: Driving Pressure
        for name in LUNG_PROFILES:
            sub = vt_df[vt_df["profile"] == name]
            if sub.empty:
                continue
            color = PROFILE_COLORS.get(name, "#457b9d")
            ax_vt_dp.plot(
                sub["tidal_volume_ml"], sub["driving_pressure"],
                color=color, linestyle="-", linewidth=2.4, marker="o", markersize=4,
                label=f"{name} Driving Pressure",
            )
        ax_vt_dp.axhline(c.max_driving_pressure, color="#d90429", linestyle=":", linewidth=1.6, label=f"DeltaP Limit ({c.max_driving_pressure:.0f} cmH2O)")
        ax_vt_dp.set_title("Tidal Volume Sweep: Driving Pressure Response", fontsize=12, fontweight="bold")
        ax_vt_dp.set_xlabel("Tidal Volume (mL)", fontsize=10, fontweight="semibold")
        ax_vt_dp.set_ylabel("Driving Pressure (cmH2O)", fontsize=10, fontweight="semibold")
        ax_vt_dp.grid(True, linestyle="--", alpha=0.4)
        ax_vt_dp.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

        # 3. PEEP sweep: Alveolar/Plateau Pressure
        for name in LUNG_PROFILES:
            sub = peep_df[peep_df["profile"] == name]
            if sub.empty:
                continue
            color = PROFILE_COLORS.get(name, "#457b9d")
            ax_peep_p.plot(
                sub["peep_cmh2o"], sub["plateau_pressure"],
                color=color, linestyle="-", linewidth=2.4, marker="s", markersize=4,
                label=f"{name} Pplat / Palv",
            )
        ax_peep_p.axhline(c.max_plateau_pressure, color="#d90429", linestyle=":", linewidth=1.6, label=f"Pplat Limit ({c.max_plateau_pressure:.0f} cmH2O)")
        ax_peep_p.set_title("PEEP Sweep: Alveolar & Plateau Pressure Response", fontsize=12, fontweight="bold")
        ax_peep_p.set_xlabel("PEEP (cmH2O)", fontsize=10, fontweight="semibold")
        ax_peep_p.set_ylabel("Plateau / Alveolar Pressure (cmH2O)", fontsize=10, fontweight="semibold")
        ax_peep_p.grid(True, linestyle="--", alpha=0.4)
        ax_peep_p.legend(loc="upper left", fontsize=8.5, framealpha=0.92)

        # 4. PEEP sweep: Driving Pressure (Alveolar Recruitment vs Overdistension)
        for name in LUNG_PROFILES:
            sub = peep_df[peep_df["profile"] == name]
            if sub.empty:
                continue
            color = PROFILE_COLORS.get(name, "#457b9d")
            ax_peep_dp.plot(
                sub["peep_cmh2o"], sub["driving_pressure"],
                color=color, linestyle="-", linewidth=2.4, marker="s", markersize=4,
                label=f"{name} Driving Pressure",
            )
        ax_peep_dp.axhline(c.max_driving_pressure, color="#d90429", linestyle=":", linewidth=1.6, label=f"DeltaP Limit ({c.max_driving_pressure:.0f} cmH2O)")
        ax_peep_dp.set_title("PEEP Sweep: Driving Pressure (Recruitment Curve)", fontsize=12, fontweight="bold")
        ax_peep_dp.set_xlabel("PEEP (cmH2O)", fontsize=10, fontweight="semibold")
        ax_peep_dp.set_ylabel("Driving Pressure (cmH2O)", fontsize=10, fontweight="semibold")
        ax_peep_dp.grid(True, linestyle="--", alpha=0.4)
        ax_peep_dp.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

        fig.suptitle(
            "2-Compartment Lung Mechanics Response Curves: Normal vs ARDS vs COPD",
            fontsize=13.5,
            fontweight="bold",
        )

        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        return output_path
    finally:
        plt.close("all")


def run_lung_mechanics(
    output_png: Optional[Path] = None,
    dpi: int = 300,
    quiet: bool = False,
) -> int:
    """Computes Vt/PEEP mechanics sweeps across Normal/ARDS/COPD and saves PNG."""
    target_png = Path(output_png) if output_png else (PROJECT_ROOT / DEFAULT_OUTPUT_PNG)
    if not target_png.is_absolute():
        target_png = PROJECT_ROOT / target_png

    vt_df = compute_tidal_volume_sweep()
    peep_df = compute_peep_sweep()
    render_lung_mechanics_curves(vt_df=vt_df, peep_df=peep_df, output_path=target_png, dpi=dpi)

    if not quiet:
        print("=" * 84)
        print("2-COMPARTMENT LUNG MECHANICS RESPONSE CURVES (NORMAL / ARDS / COPD)")
        print("=" * 84)
        for name, state in LUNG_PROFILES.items():
            sub_vt = vt_df[vt_df["profile"] == name]
            print(
                f"  {name:<7} (C={state.compliance_ml_cmh2o:.0f} mL/cmH2O, R={state.airway_resistance:.0f}) | "
                f"Pplat=[{sub_vt['plateau_pressure'].min():.1f}, {sub_vt['plateau_pressure'].max():.1f}] | "
                f"DeltaP=[{sub_vt['driving_pressure'].min():.1f}, {sub_vt['driving_pressure'].max():.1f}] cmH2O"
            )
        print("=" * 84)
        print(f"[INFO] Lung mechanics curves PNG saved to: {target_png.as_posix()}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot 2-compartment compliance and resistance response curves.")
    parser.add_argument("--output-png", type=Path, default=None, help="Output PNG path.")
    parser.add_argument("--dpi", type=int, default=300, help="Output PNG resolution (default: 300).")
    parser.add_argument("--quiet", action="store_true", help="Suppress terminal output.")
    args = parser.parse_args()

    exit_code = run_lung_mechanics(output_png=args.output_png, dpi=args.dpi, quiet=args.quiet)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
