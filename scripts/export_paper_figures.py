"""
Publication-Resolution PNG/SVG Vector Figure Exporter for Academic Paper.

Exports 300-DPI PNG and vector SVG figures to outputs/figures/ by reusing the
repository's validated clinical figure renderers:
1. roc_comparison (.png / .svg)
2. calibration_curve (.png / .svg)
3. shap_summary (.png / .svg)
4. simulation_comparison_24h (.png / .svg)

Validates non-empty PNG magic bytes and SVG headers, and ensures all matplotlib
figures are closed via plt.close('all').

Assigned for Week 10 Task 10.9 (Issue #251).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from plot_calibration_curve import (
    evaluate_cohort_calibrations,
    render_calibration_curves,
)
from plot_roc_comparison import (
    generate_oof_roc_comparison,
    render_roc_comparison,
    resolve_cohort_path,
)
from plot_shap_summary import (
    compute_shap_values,
    rank_shap_predictors,
    render_shap_summary,
)
from plot_simulation_comparison import (
    extract_simulation_trajectories,
    render_simulation_comparison,
)
from src.adaptive.simulator import RespiratorySimulator
from src.models.trainer import (
    LightGBMEstimatorWrapper,
    RespiratoryPredictorSuite,
    TrainingConfig,
)

DEFAULT_OUTPUT_DIR = Path("outputs") / "figures"
PNG_MAGIC_HEADER = b"\x89PNG\r\n\x1a\n"

FIGURE_BASENAMES: Tuple[str, ...] = (
    "roc_comparison",
    "calibration_curve",
    "shap_summary",
    "simulation_comparison_24h",
)


def validate_png_header(path: Path) -> bool:
    """Verifies that path exists, is non-empty, and starts with PNG magic bytes."""
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        return False
    with p.open("rb") as fh:
        header = fh.read(8)
    return header == PNG_MAGIC_HEADER


def validate_svg_header(path: Path) -> bool:
    """Verifies that path exists, is non-empty, and contains a valid <svg header."""
    p = Path(path)
    if not p.is_file() or p.stat().st_size == 0:
        return False
    with p.open("r", encoding="utf-8", errors="ignore") as fh:
        head = fh.read(512)
    return "<svg" in head


def export_figure_pair(
    render_fn: Any,
    output_dir: Path,
    basename: str,
    dpi: int = 300,
    **render_kwargs: Any,
) -> Dict[str, Any]:
    """Renders both 300-DPI PNG and vector SVG for a figure and validates headers."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{basename}.png"
    svg_path = out_dir / f"{basename}.svg"

    try:
        render_fn(output_path=png_path, dpi=dpi, **render_kwargs)
        render_fn(output_path=svg_path, dpi=dpi, **render_kwargs)
    finally:
        plt.close("all")

    png_ok = validate_png_header(png_path)
    svg_ok = validate_svg_header(svg_path)
    if not png_ok:
        raise ValueError(f"Invalid or empty PNG exported at {png_path}")
    if not svg_ok:
        raise ValueError(f"Invalid or empty SVG exported at {svg_path}")

    return {
        "name": basename,
        "png_path": png_path,
        "svg_path": svg_path,
        "png_bytes": int(png_path.stat().st_size),
        "svg_bytes": int(svg_path.stat().st_size),
        "png_valid": png_ok,
        "svg_valid": svg_ok,
    }


def export_all_paper_figures(
    output_dir: Optional[Path] = None,
    cohort_path: Optional[Path] = None,
    n_splits: int = 5,
    dpi: int = 300,
    random_state: int = 42,
    quiet: bool = False,
) -> List[Dict[str, Any]]:
    """
    Generates all 4 academic paper figures in both 300-DPI PNG and SVG vector
    formats under output_dir (default: outputs/figures/).
    """
    target_dir = Path(output_dir) if output_dir else (PROJECT_ROOT / DEFAULT_OUTPUT_DIR)
    if not target_dir.is_absolute():
        target_dir = PROJECT_ROOT / target_dir

    resolved_cohort = resolve_cohort_path(cohort_path=cohort_path)
    df = pd.read_csv(resolved_cohort, low_memory=False)
    suite = RespiratoryPredictorSuite(
        config=TrainingConfig(
            data_path=str(resolved_cohort),
            target_column="target_deterioration_lead",
            n_splits=n_splits,
            random_state=random_state,
        )
    )
    prepared_df, feature_cols = suite.prepare_features(df)

    # 1. ROC Comparison
    roc_results, roc_meta = generate_oof_roc_comparison(
        df=prepared_df,
        feature_cols=feature_cols,
        target_col="target_deterioration_lead",
        group_col="subject_id",
        n_splits=n_splits,
        random_state=random_state,
    )
    roc_info = export_figure_pair(
        render_roc_comparison,
        output_dir=target_dir,
        basename="roc_comparison",
        dpi=dpi,
        roc_results=roc_results,
        metadata=roc_meta,
    )

    # 2. Calibration Curve
    cal_results, cal_probs, _ = evaluate_cohort_calibrations(
        cohort_path=resolved_cohort,
        n_splits=n_splits,
        n_bins=10,
        random_state=random_state,
    )
    cal_info = export_figure_pair(
        render_calibration_curves,
        output_dir=target_dir,
        basename="calibration_curve",
        dpi=dpi,
        calibration_results=cal_results,
        model_probs=cal_probs,
    )

    # 3. SHAP Summary
    X = prepared_df[feature_cols].to_numpy(dtype=float)
    y = prepared_df["target_deterioration_lead"].to_numpy(dtype=int)
    lgbm_model = LightGBMEstimatorWrapper(random_state=random_state)
    lgbm_model.fit(X, y)
    shap_mat, method_used = compute_shap_values(lgbm_model, X, y=y, random_state=random_state)
    shap_rankings = rank_shap_predictors(shap_mat, feature_cols, top_n=15)
    shap_info = export_figure_pair(
        render_shap_summary,
        output_dir=target_dir,
        basename="shap_summary",
        dpi=dpi,
        shap_matrix=shap_mat,
        X=X,
        feature_names=feature_cols,
        rankings=shap_rankings,
        method_used=method_used,
        metadata={"n_rows": int(len(prepared_df))},
    )

    # 4. 24h Acute Lung Injury Simulation Comparison
    sim = RespiratorySimulator()
    sim_res = sim.run_comparative_simulation(scenario="acute_lung_injury", total_steps=24)
    sim_df, sim_metrics = extract_simulation_trajectories(sim_res)
    sim_info = export_figure_pair(
        render_simulation_comparison,
        output_dir=target_dir,
        basename="simulation_comparison_24h",
        dpi=dpi,
        df=sim_df,
        metrics=sim_metrics,
    )

    results = [roc_info, cal_info, shap_info, sim_info]
    if not quiet:
        print("=" * 88)
        print("ACADEMIC PAPER HIGH-RESOLUTION PNG & SVG VECTOR FIGURE EXPORT")
        print("=" * 88)
        print(f"[*] Output Directory: {target_dir.as_posix()} | Resolution: {dpi} DPI")
        print("-" * 88)
        for item in results:
            print(
                f"  {item['name']:<26} | PNG={item['png_bytes']:>8,} B (valid={item['png_valid']}) | "
                f"SVG={item['svg_bytes']:>9,} B (valid={item['svg_valid']})"
            )
        print("=" * 88)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Export 300-DPI PNG and SVG vector figures for academic paper.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (default: outputs/figures/).")
    parser.add_argument("--cohort-path", type=Path, default=None, help="Path to cohort CSV.")
    parser.add_argument("--dpi", type=int, default=300, help="PNG resolution in DPI (default: 300).")
    parser.add_argument("--quiet", action="store_true", help="Suppress terminal output.")
    args = parser.parse_args()

    try:
        export_all_paper_figures(
            output_dir=args.output_dir,
            cohort_path=args.cohort_path,
            dpi=args.dpi,
            quiet=args.quiet,
        )
    except Exception as exc:
        print(f"[ERROR] Failed to export paper figures: {exc}", file=sys.stderr)
        sys.exit(1)
    sys.exit(0)


if __name__ == "__main__":
    main()
