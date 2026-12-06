"""
Variance Inflation Factor (VIF) & Multicollinearity Analysis Script.

Evaluates multicollinearity among raw physiological vitals and causal temporal
features (3-hour rolling means/stds from src/features/rolling.py and 3-hour
deltas/slopes from src/features/deltas.py) using clean median-imputed numeric
matrices, flags redundant predictors (VIF > 10), and exports a zero-emoji
Markdown report to outputs/vif_analysis_report.md.

Assigned for Week 4 Task 4.9 (Issue #102).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.deltas import (
    DEFAULT_DELTA_COLUMNS,
    add_delta_features,
    get_delta_feature_names,
)
from src.features.rolling import (
    DEFAULT_ROLLING_COLUMNS,
    generate_rolling_features,
    get_rolling_feature_names,
)

DEFAULT_COHORT_CANDIDATES = [
    Path("outputs") / "respiratory_cohort.csv",
    Path("outputs") / "processed_mimic_cohort.csv",
]
DEFAULT_OUTPUT_MD = Path("outputs") / "vif_analysis_report.md"

BASE_PHYSIOLOGICAL_COLUMNS: Tuple[str, ...] = (
    "spo2",
    "heart_rate",
    "respiratory_rate",
    "mean_arterial_pressure",
    "fio2",
    "peep",
    "driving_pressure",
    "pf_ratio",
    "sf_ratio",
    "rox_index",
)

VIF_LOW_THRESHOLD = 5.0
VIF_HIGH_THRESHOLD = 10.0


def resolve_cohort_path(
    cohort_path: Optional[Path] = None,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Resolves cohort CSV path, preferring respiratory_cohort.csv then processed_mimic_cohort.csv."""
    if cohort_path is not None:
        candidate = Path(cohort_path)
        if not candidate.is_absolute() and not candidate.is_file():
            candidate = project_root / candidate
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"Cohort CSV not found at specified path: {cohort_path}")

    for rel_path in DEFAULT_COHORT_CANDIDATES:
        candidate = project_root / rel_path
        if candidate.is_file():
            return candidate

    checked = ", ".join(str(project_root / p) for p in DEFAULT_COHORT_CANDIDATES)
    raise FileNotFoundError(f"Unable to locate cohort CSV. Checked: {checked}")


def classify_vif_tier(vif_value: float) -> str:
    """Classifies a VIF score into Low (<5), Moderate (5-10), or High (>10) collinearity."""
    if np.isnan(vif_value):
        return "Unknown"
    if np.isinf(vif_value) or vif_value > VIF_HIGH_THRESHOLD:
        return "High"
    if vif_value >= VIF_LOW_THRESHOLD:
        return "Moderate"
    return "Low"


def build_feature_matrix(
    df: pd.DataFrame,
    window_hours: int = 3,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Generates causal rolling and delta temporal features, selects raw + temporal
    numeric columns present in the DataFrame, and returns (enriched_df, feature_cols).
    """
    enriched = generate_rolling_features(
        df,
        columns=DEFAULT_ROLLING_COLUMNS,
        window_hours=window_hours,
    )
    enriched = add_delta_features(
        enriched,
        columns=DEFAULT_DELTA_COLUMNS,
        window_hours=window_hours,
    )

    candidate_cols: List[str] = []
    for col in BASE_PHYSIOLOGICAL_COLUMNS:
        if col in enriched.columns and col not in candidate_cols:
            candidate_cols.append(col)
    for col in get_rolling_feature_names(DEFAULT_ROLLING_COLUMNS, window_hours=window_hours):
        if col in enriched.columns and col not in candidate_cols:
            candidate_cols.append(col)
    for col in get_delta_feature_names(DEFAULT_DELTA_COLUMNS, window_hours=window_hours):
        if col in enriched.columns and col not in candidate_cols:
            candidate_cols.append(col)

    return enriched, candidate_cols


def prepare_median_imputed_matrix(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Coerces selected columns to numeric, drops all-NaN or zero-variance columns,
    and performs column-wise median imputation.
    Returns (clean_df, dropped_constant_cols).
    """
    if df.empty:
        return pd.DataFrame(), list(feature_columns)

    numeric_df = pd.DataFrame(index=df.index)
    dropped: List[str] = []

    for col in feature_columns:
        if col not in df.columns:
            dropped.append(col)
            continue
        series = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        non_null = series.dropna()
        if non_null.empty:
            dropped.append(col)
            continue
        med = float(non_null.median())
        imputed = series.fillna(med)
        if float(imputed.std(ddof=0)) <= 1e-12:
            dropped.append(col)
            continue
        numeric_df[col] = imputed

    return numeric_df, dropped


def compute_vif_scores(
    df: pd.DataFrame,
    feature_columns: Optional[Sequence[str]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Computes Variance Inflation Factors (VIF = 1 / (1 - R^2)) across all valid
    numeric features after median imputation and standardization.
    Returns (vif_df sorted descending by VIF, dropped_constant_cols).
    """
    cols = list(feature_columns) if feature_columns is not None else list(df.columns)
    clean_df, dropped = prepare_median_imputed_matrix(df, cols)

    if clean_df.empty or len(clean_df.columns) < 2:
        empty_vif = pd.DataFrame(
            columns=["feature", "r_squared", "vif", "collinearity_tier", "redundant_flag"]
        )
        return empty_vif, dropped

    # Standardize columns for numerical stability during OLS fits
    X_raw = clean_df.values.astype(float)
    means = np.mean(X_raw, axis=0)
    stds = np.std(X_raw, axis=0, ddof=0)
    stds = np.where(stds <= 1e-12, 1.0, stds)
    X_std = (X_raw - means) / stds

    col_names = list(clean_df.columns)
    n_features = len(col_names)
    rows: List[Dict[str, object]] = []

    for j in range(n_features):
        y = X_std[:, j]
        X_other = np.delete(X_std, j, axis=1)

        model = LinearRegression(fit_intercept=True)
        model.fit(X_other, y)
        y_pred = model.predict(X_other)

        ss_res = float(np.sum((y - y_pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        if ss_tot <= 1e-15:
            r_sq = 0.0
        else:
            r_sq = float(np.clip(1.0 - (ss_res / ss_tot), 0.0, 1.0))

        denom = 1.0 - r_sq
        if denom <= 1e-10:
            vif_val = float("inf")
        else:
            vif_val = float(1.0 / denom)

        tier = classify_vif_tier(vif_val)
        rows.append({
            "feature": col_names[j],
            "r_squared": round(r_sq, 4),
            "vif": round(vif_val, 2) if not np.isinf(vif_val) else float("inf"),
            "collinearity_tier": tier,
            "redundant_flag": bool(np.isinf(vif_val) or vif_val > VIF_HIGH_THRESHOLD),
        })

    vif_df = pd.DataFrame(rows)
    vif_df = vif_df.sort_values(by=["vif", "feature"], ascending=[False, True]).reset_index(drop=True)
    return vif_df, dropped


def format_terminal_summary(
    vif_df: pd.DataFrame,
    dropped_cols: Sequence[str],
    source_path: Optional[Path] = None,
) -> str:
    """Formats VIF analysis table and tier counts for terminal stdout."""
    lines: List[str] = []
    lines.append("=" * 86)
    lines.append("MIMIC-IV MULTICOLLINEARITY & VARIANCE INFLATION FACTOR (VIF) ANALYSIS")
    lines.append("Week 4 Task 4.9: Raw Vitals, 3h Rolling Aggregates & Causal Deltas")
    lines.append("=" * 86)
    if source_path is not None:
        lines.append(f"[*] Cohort Source:      {source_path.as_posix()}")

    n_low = int((vif_df["collinearity_tier"] == "Low").sum()) if not vif_df.empty else 0
    n_mod = int((vif_df["collinearity_tier"] == "Moderate").sum()) if not vif_df.empty else 0
    n_high = int((vif_df["collinearity_tier"] == "High").sum()) if not vif_df.empty else 0

    lines.append(f"[*] Evaluated Features: {len(vif_df)} (Low <5: {n_low} | Moderate 5-10: {n_mod} | High >10: {n_high})")
    if dropped_cols:
        lines.append(f"[*] Excluded (Constant/Empty): {', '.join(dropped_cols)}")
    lines.append("-" * 86)
    lines.append(f"{'Feature':<34} {'R^2':>10} {'VIF':>12} {'Tier':<12} {'Redundant (>10)':<15}")
    lines.append("-" * 86)

    for _, row in vif_df.iterrows():
        vif_s = "inf" if np.isinf(row["vif"]) else f"{row['vif']:.2f}"
        red_s = "YES" if row["redundant_flag"] else "NO"
        lines.append(
            f"{str(row['feature']):<34} "
            f"{float(row['r_squared']):>10.4f} "
            f"{vif_s:>12} "
            f"{str(row['collinearity_tier']):<12} "
            f"{red_s:<15}"
        )

    lines.append("=" * 86)
    return "\n".join(lines)


def generate_markdown_report(
    vif_df: pd.DataFrame,
    dropped_cols: Sequence[str],
    source_path: Optional[Path] = None,
    output_path: Optional[Path] = None,
) -> str:
    """Generates a zero-emoji Markdown VIF analysis report highlighting collinearity groups."""
    n_low = int((vif_df["collinearity_tier"] == "Low").sum()) if not vif_df.empty else 0
    n_mod = int((vif_df["collinearity_tier"] == "Moderate").sum()) if not vif_df.empty else 0
    n_high = int((vif_df["collinearity_tier"] == "High").sum()) if not vif_df.empty else 0

    lines: List[str] = []
    lines.append("# Variance Inflation Factor (VIF) & Collinearity Analysis Report")
    lines.append("")
    lines.append("> **Week 4 Task 4.9 Deliverable** | Issue: `#102`")
    lines.append("")
    if source_path is not None:
        lines.append(f"- **Cohort Source**: `{source_path.as_posix()}`")
    lines.append("- **Imputation Strategy**: Column-wise median imputation on numeric matrix; zero-variance features excluded.")
    lines.append(
        f"- **Collinearity Summary**: `{len(vif_df)}` evaluated features — "
        f"**Low (`VIF < 5`)**: `{n_low}`, **Moderate (`5 <= VIF <= 10`)**: `{n_mod}`, **High / Redundant (`VIF > 10`)**: `{n_high}`"
    )
    if dropped_cols:
        lines.append(f"- **Excluded Zero-Variance / Empty Columns**: `{', '.join(dropped_cols)}`")
    lines.append("")

    for tier_label, tier_desc in [
        ("High", "High Collinearity / Redundant Predictors (VIF > 10)"),
        ("Moderate", "Moderate Collinearity Features (5 <= VIF <= 10)"),
        ("Low", "Low Collinearity Features (VIF < 5)"),
    ]:
        lines.append(f"## {tier_desc}")
        lines.append("")
        sub = vif_df[vif_df["collinearity_tier"] == tier_label] if not vif_df.empty else pd.DataFrame()
        if sub.empty:
            lines.append("*No features in this collinearity group.*")
            lines.append("")
            continue

        lines.append("| Feature | R-Squared | VIF | Collinearity Tier | Redundant Flag |")
        lines.append("| :--- | :---: | :---: | :---: | :---: |")
        for _, row in sub.iterrows():
            vif_s = "`inf`" if np.isinf(row["vif"]) else f"`{row['vif']:.2f}`"
            red_s = "YES" if row["redundant_flag"] else "NO"
            lines.append(
                f"| `{row['feature']}` | `{float(row['r_squared']):.4f}` | {vif_s} | {row['collinearity_tier']} | {red_s} |"
            )
        lines.append("")

    lines.append("---")
    lines.append("*Generated by `scripts/vif_analysis.py` for MIMIC-IV Ventilator System.*")
    lines.append("")

    content = "\n".join(lines)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(content, encoding="utf-8")

    return content


def run_vif_analysis(
    cohort_path: Optional[Path] = None,
    output_md: Optional[Path] = None,
    window_hours: int = 3,
    quiet: bool = False,
) -> int:
    """Executes temporal feature engineering, VIF calculation, and markdown export."""
    target_md = Path(output_md) if output_md else (PROJECT_ROOT / DEFAULT_OUTPUT_MD)
    if not target_md.is_absolute():
        target_md = PROJECT_ROOT / target_md

    try:
        resolved_source = resolve_cohort_path(cohort_path=cohort_path)
        df = pd.read_csv(resolved_source, low_memory=False)
        enriched_df, feature_cols = build_feature_matrix(df, window_hours=window_hours)
        vif_df, dropped_cols = compute_vif_scores(enriched_df, feature_columns=feature_cols)
    except Exception as exc:
        print(f"[ERROR] Failed to run VIF analysis: {exc}", file=sys.stderr)
        return 1

    if vif_df.empty:
        print("[ERROR] Insufficient valid numeric features to compute VIF.", file=sys.stderr)
        return 1

    if not quiet:
        print(format_terminal_summary(vif_df, dropped_cols, source_path=resolved_source))

    generate_markdown_report(
        vif_df,
        dropped_cols,
        source_path=resolved_source,
        output_path=target_md,
    )

    if not quiet:
        print(f"\n[INFO] VIF analysis report saved cleanly to: {target_md.as_posix()}")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate multicollinearity and compute Variance Inflation Factors (VIF)."
    )
    parser.add_argument(
        "--cohort-path",
        type=Path,
        default=None,
        help="Path to cohort CSV (defaults to outputs/respiratory_cohort.csv or outputs/processed_mimic_cohort.csv).",
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=None,
        help="Output Markdown report path (default: outputs/vif_analysis_report.md).",
    )
    parser.add_argument(
        "--window-hours",
        type=int,
        default=3,
        help="Rolling/delta window length in hours (default: 3).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress terminal summary output.",
    )
    args = parser.parse_args()

    exit_code = run_vif_analysis(
        cohort_path=args.cohort_path,
        output_md=args.output_md,
        window_hours=args.window_hours,
        quiet=args.quiet,
    )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
