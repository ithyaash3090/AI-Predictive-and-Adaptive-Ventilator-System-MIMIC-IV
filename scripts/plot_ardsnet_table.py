"""
Visual ARDSNet Lower-PEEP / FiO2 Titration Grid Matrix & Safety Envelope.

Renders the standard NIH NHLBI ARDSNet lower-PEEP / higher-FiO2 titration
lookup matrix alongside the lung-protective pressure safety envelope
(Plateau Pressure <= 30 cmH2O and Driving Pressure <= 14 cmH2O from
src/adaptive/controller.py SafetyConstraints).

Generates:
- High-resolution 2-panel PNG at outputs/ardsnet_titration_table.png
  (closing figures cleanly via plt.close('all'))
- Structured JSON summary at outputs/ardsnet_titration_summary.json
- Zero-emoji Markdown report at outputs/ardsnet_titration_report.md

Assigned for Week 8 Task 8.1 (Issue #199).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptive.controller import SafetyConstraints

DEFAULT_OUTPUT_PNG = Path("outputs") / "ardsnet_titration_table.png"
DEFAULT_OUTPUT_JSON = Path("outputs") / "ardsnet_titration_summary.json"
DEFAULT_OUTPUT_MD = Path("outputs") / "ardsnet_titration_report.md"

# Standard NIH NHLBI ARDSNet Lower-PEEP / Higher-FiO2 titration ladder
ARDSNET_LOWER_PEEP_LADDER: Tuple[Tuple[float, float], ...] = (
    (0.30, 5.0),
    (0.40, 5.0),
    (0.40, 8.0),
    (0.50, 8.0),
    (0.50, 10.0),
    (0.60, 10.0),
    (0.70, 10.0),
    (0.70, 12.0),
    (0.70, 14.0),
    (0.80, 14.0),
    (0.90, 14.0),
    (0.90, 16.0),
    (0.90, 18.0),
    (1.00, 18.0),
    (1.00, 20.0),
    (1.00, 22.0),
    (1.00, 24.0),
)

ZONE_COLORS = {
    "Standard (PEEP 5-8)": "#2a9d8f",
    "Moderate (PEEP 10-14)": "#e9c46a",
    "High Rescue (PEEP 16-24)": "#e76f51",
}


def _classify_zone(peep: float) -> str:
    if peep <= 8.0:
        return "Standard (PEEP 5-8)"
    if peep <= 14.0:
        return "Moderate (PEEP 10-14)"
    return "High Rescue (PEEP 16-24)"


def build_ardsnet_lower_peep_table(
    constraints: Optional[SafetyConstraints] = None,
) -> List[Dict[str, Any]]:
    """
    Constructs the ARDSNet lower-PEEP / FiO2 step matrix annotated with plateau
    pressure (<=30 cmH2O) and driving pressure (<=14 cmH2O) safety headroom.
    """
    c = constraints or SafetyConstraints()
    rows: List[Dict[str, Any]] = []
    for idx, (fio2, peep) in enumerate(ARDSNET_LOWER_PEEP_LADDER, start=1):
        pplat_headroom_dp = float(c.max_plateau_pressure - peep)
        effective_dp_limit = float(min(c.max_driving_pressure, max(0.0, pplat_headroom_dp)))
        rows.append(
            {
                "step": idx,
                "fio2": round(float(fio2), 2),
                "peep_cmh2o": round(float(peep), 1),
                "max_plateau_pressure_cmh2o": round(float(c.max_plateau_pressure), 1),
                "max_driving_pressure_cmh2o": round(float(c.max_driving_pressure), 1),
                "pplat_headroom_dp_cmh2o": round(pplat_headroom_dp, 1),
                "effective_dp_limit_cmh2o": round(effective_dp_limit, 1),
                "within_controller_peep_cap": bool(peep <= c.max_peep),
                "risk_zone": _classify_zone(peep),
            }
        )
    return rows


def evaluate_pressure_safety_envelope(
    peep_cmh2o: float,
    plateau_pressure_cmh2o: float,
    constraints: Optional[SafetyConstraints] = None,
) -> Dict[str, Any]:
    """
    Checks whether a (PEEP, Plateau Pressure) pair satisfies ARDSNet safety
    bounds: Pplat <= 30 cmH2O and Driving Pressure (Pplat - PEEP) <= 14 cmH2O.
    """
    c = constraints or SafetyConstraints()
    driving_p = float(plateau_pressure_cmh2o - peep_cmh2o)
    pplat_ok = bool(plateau_pressure_cmh2o <= c.max_plateau_pressure)
    dp_ok = bool(0.0 < driving_p <= c.max_driving_pressure)
    return {
        "peep_cmh2o": round(float(peep_cmh2o), 2),
        "plateau_pressure_cmh2o": round(float(plateau_pressure_cmh2o), 2),
        "driving_pressure_cmh2o": round(driving_p, 2),
        "plateau_safe": pplat_ok,
        "driving_pressure_safe": dp_ok,
        "all_safety_passed": bool(pplat_ok and dp_ok),
    }


def render_ardsnet_titration_grid(
    steps: Sequence[Mapping[str, Any]],
    output_path: Path,
    constraints: Optional[SafetyConstraints] = None,
    dpi: int = 300,
) -> Path:
    """
    Renders a 2-panel visual ARDSNet PEEP/FiO2 titration grid matrix (Left) and
    Plateau/Driving Pressure safety boundary envelope (Right), saving to
    output_path and closing all figures cleanly via plt.close('all').
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    c = constraints or SafetyConstraints()

    fio2_levels = sorted({float(s["fio2"]) for s in steps})
    peep_levels = sorted({float(s["peep_cmh2o"]) for s in steps})
    fio2_to_x = {val: i for i, val in enumerate(fio2_levels)}
    peep_to_y = {val: i for i, val in enumerate(peep_levels)}

    try:
        style = "seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default"
        plt.style.use(style)

        fig, (ax_grid, ax_env) = plt.subplots(1, 2, figsize=(14.5, 6.8), constrained_layout=True)

        # --- Left Panel: ARDSNet Lower-PEEP / FiO2 Grid Matrix ---
        ax_grid.set_xlim(-0.5, len(fio2_levels) - 0.5)
        ax_grid.set_ylim(-0.5, len(peep_levels) - 0.5)

        # Light background grid
        for x_i in range(len(fio2_levels)):
            for y_i in range(len(peep_levels)):
                ax_grid.add_patch(
                    mpatches.Rectangle(
                        (x_i - 0.5, y_i - 0.5),
                        1.0,
                        1.0,
                        facecolor="#f8f9fa",
                        edgecolor="#dee2e6",
                        linewidth=0.8,
                        zorder=1,
                    )
                )

        path_x: List[float] = []
        path_y: List[float] = []
        for s in steps:
            xi = fio2_to_x[float(s["fio2"])]
            yi = peep_to_y[float(s["peep_cmh2o"])]
            path_x.append(float(xi))
            path_y.append(float(yi))
            color = ZONE_COLORS.get(str(s["risk_zone"]), "#457b9d")
            ax_grid.add_patch(
                mpatches.Rectangle(
                    (xi - 0.46, yi - 0.44),
                    0.92,
                    0.88,
                    facecolor=color,
                    edgecolor="#212529",
                    linewidth=1.2,
                    alpha=0.88,
                    zorder=3,
                )
            )
            ax_grid.text(
                xi,
                yi + 0.10,
                f"S{s['step']}",
                ha="center",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color="#111111",
                zorder=4,
            )
            ax_grid.text(
                xi,
                yi - 0.18,
                f"DP<={s['effective_dp_limit_cmh2o']:.0f}",
                ha="center",
                va="center",
                fontsize=7.0,
                color="#212529",
                zorder=4,
            )

        ax_grid.plot(
            path_x,
            path_y,
            color="#1d3557",
            linewidth=1.8,
            linestyle="-",
            marker="o",
            markersize=3.0,
            alpha=0.75,
            zorder=5,
        )

        # Callout line where PEEP + 14 cmH2O DP reaches Pplat = 30 cmH2O (PEEP = 16)
        if 16.0 in peep_to_y:
            y_16 = peep_to_y[16.0]
            ax_grid.axhline(
                y_16 + 0.48,
                color="#d90429",
                linestyle="--",
                linewidth=1.5,
                zorder=6,
            )
            ax_grid.text(
                0.02,
                y_16 + 0.56,
                f"PEEP > 16 restricts DP < {c.max_driving_pressure:.0f} cmH2O (to keep Pplat <= {c.max_plateau_pressure:.0f})",
                fontsize=8.0,
                fontweight="bold",
                color="#d90429",
                ha="left",
                va="bottom",
                zorder=6,
            )

        ax_grid.set_xticks(range(len(fio2_levels)))
        ax_grid.set_xticklabels([f"{v:.2f}" for v in fio2_levels], fontsize=9.5)
        ax_grid.set_yticks(range(len(peep_levels)))
        ax_grid.set_yticklabels([f"{v:.0f}" for v in peep_levels], fontsize=9.5)
        ax_grid.set_xlabel("Inspired Oxygen Fraction (FiO2)", fontsize=10.5, fontweight="semibold")
        ax_grid.set_ylabel("PEEP (cmH2O)", fontsize=10.5, fontweight="semibold")
        ax_grid.set_title("ARDSNet Lower-PEEP / FiO2 Titration Matrix", fontsize=12.5, fontweight="bold")

        legend_patches = [
            mpatches.Patch(color=col, label=lbl, alpha=0.88)
            for lbl, col in ZONE_COLORS.items()
        ]
        ax_grid.legend(handles=legend_patches, loc="upper left", fontsize=8.0, framealpha=0.92)

        # --- Right Panel: Plateau & Driving Pressure Safety Envelope ---
        peep_grid = np.linspace(4.0, 25.0, 200)
        pplat_ceil = np.full_like(peep_grid, float(c.max_plateau_pressure))
        dp_ceil = peep_grid + float(c.max_driving_pressure)
        safe_upper = np.minimum(pplat_ceil, dp_ceil)

        ax_env.fill_between(
            peep_grid,
            peep_grid + 2.0,
            safe_upper,
            where=(safe_upper > peep_grid + 2.0),
            color="#2a9d8f",
            alpha=0.22,
            label="Lung-Protective Safe Envelope",
        )
        ax_env.plot(
            peep_grid,
            pplat_ceil,
            color="#d90429",
            linewidth=2.2,
            linestyle="-",
            label=f"Plateau Pressure Limit (Pplat <= {c.max_plateau_pressure:.0f} cmH2O)",
        )
        ax_env.plot(
            peep_grid,
            dp_ceil,
            color="#1d3557",
            linewidth=2.2,
            linestyle="--",
            label=f"Driving Pressure Limit (DeltaP <= {c.max_driving_pressure:.0f} cmH2O)",
        )
        ax_env.plot(
            peep_grid,
            peep_grid,
            color="#6c757d",
            linewidth=1.2,
            linestyle=":",
            label="Baseline PEEP (DeltaP = 0 cmH2O)",
        )

        # Highlight intersection PEEP = 16, Pplat = 30
        crit_peep = float(c.max_plateau_pressure - c.max_driving_pressure)
        ax_env.scatter(
            [crit_peep],
            [c.max_plateau_pressure],
            color="#d90429",
            s=70,
            zorder=6,
        )
        ax_env.annotate(
            f"Inflection Point\n(PEEP={crit_peep:.0f}, Pplat={c.max_plateau_pressure:.0f}, DP={c.max_driving_pressure:.0f})",
            xy=(crit_peep, c.max_plateau_pressure),
            xytext=(crit_peep - 7.5, c.max_plateau_pressure + 3.2),
            arrowprops={"arrowstyle": "->", "color": "#d90429", "lw": 1.3},
            fontsize=8.5,
            fontweight="bold",
            color="#d90429",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#d90429", "alpha": 0.92},
        )

        ax_env.set_xlim(4.0, 25.0)
        ax_env.set_ylim(4.0, 40.0)
        ax_env.set_xlabel("PEEP (cmH2O)", fontsize=10.5, fontweight="semibold")
        ax_env.set_ylabel("Plateau Pressure (cmH2O)", fontsize=10.5, fontweight="semibold")
        ax_env.set_title("Lung-Protective Pressure Safety Envelope", fontsize=12.5, fontweight="bold")
        ax_env.grid(True, linestyle="--", alpha=0.4)
        ax_env.legend(loc="lower right", fontsize=8.0, framealpha=0.92)

        fig.suptitle(
            f"ARDSNet Lower-PEEP / FiO2 Titration Protocol & Safety Boundaries "
            f"(Pplat <= {c.max_plateau_pressure:.0f} cmH2O, DeltaP <= {c.max_driving_pressure:.0f} cmH2O)",
            fontsize=13.5,
            fontweight="bold",
        )

        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        return output_path
    finally:
        plt.close("all")


def export_ardsnet_summary(
    steps: Sequence[Mapping[str, Any]],
    constraints: SafetyConstraints,
    output_json: Path,
    output_md: Path,
) -> Tuple[Path, Path]:
    """Exports structured JSON and zero-emoji Markdown ARDSNet titration summary."""
    output_json = Path(output_json)
    output_md = Path(output_md)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "protocol": "ARDSNet Lower-PEEP / Higher-FiO2",
        "safety_constraints": {
            "max_plateau_pressure_cmh2o": float(constraints.max_plateau_pressure),
            "max_driving_pressure_cmh2o": float(constraints.max_driving_pressure),
            "min_peep_cmh2o": float(constraints.min_peep),
            "max_peep_cmh2o": float(constraints.max_peep),
            "target_vt_ml_per_kg_pbw": float(constraints.target_vt_per_kg),
        },
        "n_steps": len(steps),
        "steps": [dict(s) for s in steps],
    }
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# ARDSNet Lower-PEEP / FiO2 Titration Protocol Summary",
        "",
        f"- **Plateau Pressure Limit**: <= {constraints.max_plateau_pressure:.1f} cmH2O",
        f"- **Driving Pressure Limit**: <= {constraints.max_driving_pressure:.1f} cmH2O",
        f"- **Tidal Volume Target**: {constraints.target_vt_per_kg:.1f} mL/kg PBW (bounds {constraints.min_vt_per_kg:.1f}-{constraints.max_vt_per_kg:.1f} mL/kg)",
        f"- **Controller PEEP Bounds**: {constraints.min_peep:.1f}-{constraints.max_peep:.1f} cmH2O",
        "",
        "## Titration Step Matrix",
        "",
        "| Step | FiO2 | PEEP (cmH2O) | Effective DeltaP Limit (cmH2O) | Risk Zone | Controller Cap |",
        "| ---: | :---: | :---: | :---: | --- | :---: |",
    ]
    for s in steps:
        cap_lbl = "Yes" if s["within_controller_peep_cap"] else "Rescue (>20)"
        lines.append(
            f"| {s['step']} | {s['fio2']:.2f} | {s['peep_cmh2o']:.1f} | "
            f"<= {s['effective_dp_limit_cmh2o']:.1f} | {s['risk_zone']} | {cap_lbl} |"
        )
    lines.append("")
    output_md.write_text("\n".join(lines), encoding="utf-8")
    return output_json, output_md


def run_ardsnet_table(
    output_png: Optional[Path] = None,
    output_json: Optional[Path] = None,
    output_md: Optional[Path] = None,
    dpi: int = 300,
    quiet: bool = False,
) -> int:
    """Generates the ARDSNet titration matrix PNG, JSON, and Markdown summary."""
    target_png = Path(output_png) if output_png else (PROJECT_ROOT / DEFAULT_OUTPUT_PNG)
    target_json = Path(output_json) if output_json else (PROJECT_ROOT / DEFAULT_OUTPUT_JSON)
    target_md = Path(output_md) if output_md else (PROJECT_ROOT / DEFAULT_OUTPUT_MD)
    if not target_png.is_absolute():
        target_png = PROJECT_ROOT / target_png
    if not target_json.is_absolute():
        target_json = PROJECT_ROOT / target_json
    if not target_md.is_absolute():
        target_md = PROJECT_ROOT / target_md

    constraints = SafetyConstraints()
    steps = build_ardsnet_lower_peep_table(constraints=constraints)

    render_ardsnet_titration_grid(
        steps=steps,
        output_path=target_png,
        constraints=constraints,
        dpi=dpi,
    )
    export_ardsnet_summary(
        steps=steps,
        constraints=constraints,
        output_json=target_json,
        output_md=target_md,
    )

    if not quiet:
        print("=" * 84)
        print("ARDSNET LOWER-PEEP / FIO2 TITRATION GRID & SAFETY ENVELOPE")
        print("=" * 84)
        print(
            f"[*] Safety Bounds: Pplat <= {constraints.max_plateau_pressure:.1f} cmH2O | "
            f"DeltaP <= {constraints.max_driving_pressure:.1f} cmH2O | Steps: {len(steps)}"
        )
        print("-" * 84)
        for s in steps:
            print(
                f"  Step {s['step']:>2} | FiO2={s['fio2']:.2f} | PEEP={s['peep_cmh2o']:>4.1f} cmH2O | "
                f"Eff. DP <= {s['effective_dp_limit_cmh2o']:>4.1f} cmH2O | {s['risk_zone']}"
            )
        print("=" * 84)
        print(f"[INFO] ARDSNet titration PNG saved to:      {target_png.as_posix()}")
        print(f"[INFO] ARDSNet JSON summary saved to:       {target_json.as_posix()}")
        print(f"[INFO] ARDSNet Markdown summary saved to:   {target_md.as_posix()}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Render visual ARDSNet PEEP/FiO2 titration grid matrix.")
    parser.add_argument("--output-png", type=Path, default=None, help="Output PNG path.")
    parser.add_argument("--output-json", type=Path, default=None, help="Output JSON path.")
    parser.add_argument("--output-md", type=Path, default=None, help="Output Markdown path.")
    parser.add_argument("--dpi", type=int, default=300, help="Output PNG resolution (default: 300).")
    parser.add_argument("--quiet", action="store_true", help="Suppress terminal output.")
    args = parser.parse_args()

    exit_code = run_ardsnet_table(
        output_png=args.output_png,
        output_json=args.output_json,
        output_md=args.output_md,
        dpi=args.dpi,
        quiet=args.quiet,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
