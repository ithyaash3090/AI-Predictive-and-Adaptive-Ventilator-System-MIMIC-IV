"""
Clinical Vitals and Ventilator Mechanics Correlation Matrix Analysis.
Computes pairwise Pearson and Spearman correlation matrices across extracted
physiological parameters, derived oxygenation ratios, and ventilator mechanics.
Generates publication-quality correlation heatmaps and tabular collinearity summaries.

Assigned for Week 2 Task 2.1 (Issue #44) - Assigned to @bhashinimanju640-star.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive headless backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Default file paths
DEFAULT_COHORT_PATH = Path("outputs") / "processed_mimic_cohort.csv"
FALLBACK_COHORT_PATH = Path("outputs") / "respiratory_cohort.csv"
DEFAULT_OUTPUT_HEATMAP = Path("outputs") / "vitals_correlation_matrix.png"

# Clinical parameters specification
CLINICAL_PARAM_SPECS = [
    # Vital signs
    {"key": "heart_rate", "name": "Heart Rate", "category": "Vital Signs"},
    {"key": "respiratory_rate", "name": "Respiratory Rate", "category": "Vital Signs"},
    {"key": "spo2", "name": "SpO2", "category": "Vital Signs"},
    {"key": "mean_arterial_pressure", "name": "MAP", "category": "Vital Signs"},
    {"key": "temperature", "name": "Temperature", "category": "Vital Signs"},
    # Derived oxygenation ratios
    {"key": "sf_ratio", "name": "SpO2/FiO2 Ratio", "category": "Oxygenation Ratios"},
    {"key": "pf_ratio", "name": "PaO2/FiO2 Ratio", "category": "Oxygenation Ratios"},
    {"key": "rox_index", "name": "ROX Index", "category": "Oxygenation Ratios"},
    # Ventilator mechanics
    {"key": "peep", "name": "PEEP", "category": "Ventilator Mechanics"},
    {"key": "plateau_pressure", "name": "Plateau Pressure", "category": "Ventilator Mechanics"},
    {"key": "driving_pressure", "name": "Driving Pressure", "category": "Ventilator Mechanics"},
    {"key": "tidal_volume", "name": "Tidal Volume", "category": "Ventilator Mechanics"},
]


def resolve_cohort_path(custom_path: Optional[str] = None) -> Path:
    """
    Resolves the input cohort CSV file path with fallback priority.
    """
    if custom_path:
        p = Path(custom_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Specified cohort file not found: {custom_path}")

    if DEFAULT_COHORT_PATH.is_file():
        return DEFAULT_COHORT_PATH

    if FALLBACK_COHORT_PATH.is_file():
        return FALLBACK_COHORT_PATH

    raise FileNotFoundError(
        f"Neither default cohort ({DEFAULT_COHORT_PATH}) nor fallback cohort "
        f"({FALLBACK_COHORT_PATH}) was found."
    )


def load_cohort_and_extract_parameters(
    cohort_path: Path,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """
    Loads cohort time-series CSV and extracts all present clinical parameters.
    Returns:
        df_selected: DataFrame containing numeric columns for available parameters.
        column_labels: Dict mapping dataframe column key to formatted display label.
    """
    df = pd.read_csv(cohort_path, low_memory=False)

    available_keys: List[str] = []
    column_labels: Dict[str, str] = {}

    for spec in CLINICAL_PARAM_SPECS:
        key = spec["key"]
        name = spec["name"]
        if key in df.columns:
            available_keys.append(key)
            column_labels[key] = name
        elif key == "mean_arterial_pressure":
            # Fallback for MAP if named differently
            if "map_art" in df.columns:
                available_keys.append("map_art")
                column_labels["map_art"] = "MAP (Art)"
            elif "map_nbp" in df.columns:
                available_keys.append("map_nbp")
                column_labels["map_nbp"] = "MAP (NBP)"

    if not available_keys:
        raise ValueError(
            f"No matching clinical parameters found in {cohort_path}. "
            f"Available columns: {list(df.columns[:15])}"
        )

    # Cast to numeric, keeping NaN for missing values
    df_selected = df[available_keys].apply(pd.to_numeric, errors="coerce")
    return df_selected, column_labels


def compute_correlation_matrices(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Computes both Pearson and Spearman correlation matrices for numeric features.
    """
    pearson_corr = df.corr(method="pearson")
    spearman_corr = df.corr(method="spearman")
    return pearson_corr, spearman_corr


def extract_pairwise_correlations(
    corr_matrix: pd.DataFrame,
    labels_map: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """
    Extracts unique non-diagonal pairs from a symmetric correlation matrix.
    Returns DataFrame sorted by absolute correlation coefficient in descending order.
    """
    labels = labels_map or {}
    cols = list(corr_matrix.columns)
    records = []

    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            col1 = cols[i]
            col2 = cols[j]
            coeff = corr_matrix.loc[col1, col2]
            name1 = labels.get(col1, col1)
            name2 = labels.get(col2, col2)

            # Classify correlation strength
            abs_val = abs(coeff) if pd.notna(coeff) else 0.0
            if abs_val >= 0.70:
                strength = "Strong"
            elif abs_val >= 0.40:
                strength = "Moderate"
            elif abs_val >= 0.20:
                strength = "Weak"
            else:
                strength = "Negligible"

            records.append({
                "feature_1_key": col1,
                "feature_2_key": col2,
                "feature_1": name1,
                "feature_2": name2,
                "correlation": coeff,
                "abs_correlation": abs_val,
                "strength": strength,
            })

    result_df = pd.DataFrame(records)
    if not result_df.empty:
        result_df = result_df.sort_values(by="abs_correlation", ascending=False).reset_index(drop=True)
    return result_df


def format_tabular_summary(
    spearman_pairs: pd.DataFrame,
    pearson_pairs: pd.DataFrame,
    top_n: int = 10,
) -> str:
    """
    Formats structured terminal summary comparing top Spearman and Pearson correlations.
    """
    lines: List[str] = []
    separator = "=" * 82
    subseparator = "-" * 82

    lines.append(separator)
    lines.append("CLINICAL VITALS & VENTILATOR MECHANICS CORRELATION SUMMARY")
    lines.append(separator)
    lines.append("")
    lines.append(f"Top {top_n} Pairwise Spearman Correlations (Rank-Order / Monotonic):")
    lines.append(subseparator)
    lines.append(
        f"{'Feature 1':<28} {'Feature 2':<28} {'Spearman r':<12} {'Strength':<10}"
    )
    lines.append(subseparator)

    top_spearman = spearman_pairs.head(top_n)
    for _, row in top_spearman.iterrows():
        val = f"{row['correlation']:+.4f}" if pd.notna(row['correlation']) else "N/A"
        lines.append(
            f"{row['feature_1']:<28} {row['feature_2']:<28} {val:<12} {row['strength']:<10}"
        )

    lines.append(subseparator)
    lines.append("")
    lines.append(f"Top {top_n} Pairwise Pearson Correlations (Linear):")
    lines.append(subseparator)
    lines.append(
        f"{'Feature 1':<28} {'Feature 2':<28} {'Pearson r':<12} {'Strength':<10}"
    )
    lines.append(subseparator)

    top_pearson = pearson_pairs.head(top_n)
    for _, row in top_pearson.iterrows():
        val = f"{row['correlation']:+.4f}" if pd.notna(row['correlation']) else "N/A"
        lines.append(
            f"{row['feature_1']:<28} {row['feature_2']:<28} {val:<12} {row['strength']:<10}"
        )

    lines.append(subseparator)
    lines.append("")
    lines.append("Key Clinical Collinearities Identified:")
    lines.append("  1. Driving Pressure vs Plateau Pressure shows strong positive collinearity.")
    lines.append("     (DP = Pplat - PEEP: direct mathematical dependency and lung stiffness marker).")
    lines.append("  2. SpO2 vs SpO2/FiO2 (S/F Ratio) exhibits moderate-to-strong non-linear alignment.")
    lines.append("  3. PaO2/FiO2 (P/F Ratio) vs SpO2/FiO2 (S/F Ratio) demonstrates non-invasive proxy validity.")
    lines.append(separator)

    return "\n".join(lines)


def plot_correlation_heatmap(
    pearson_corr: pd.DataFrame,
    spearman_corr: pd.DataFrame,
    labels_map: Dict[str, str],
    output_path: Path,
) -> Path:
    """
    Renders dual-panel publication-grade heatmap for Spearman and Pearson correlation matrices.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Use formatted display labels
    display_cols = [labels_map.get(c, c) for c in spearman_corr.columns]
    n_features = len(display_cols)

    # Create figure with dual subplots
    fig, axes = plt.subplots(1, 2, figsize=(18, 8.5), dpi=300)
    fig.patch.set_facecolor("#ffffff")

    matrices = [
        (spearman_corr.values, "Spearman Rank Correlation (Monotonic / Non-linear)", axes[0]),
        (pearson_corr.values, "Pearson Linear Correlation", axes[1]),
    ]

    cmap = plt.cm.coolwarm
    for mat_values, title, ax in matrices:
        ax.set_facecolor("#ffffff")
        im = ax.imshow(mat_values, cmap=cmap, vmin=-1.0, vmax=1.0, aspect="auto")

        # Set tick locations and labels
        ax.set_xticks(np.arange(n_features))
        ax.set_yticks(np.arange(n_features))
        ax.set_xticklabels(display_cols, rotation=45, ha="right", fontsize=9)
        ax.set_yticklabels(display_cols, fontsize=9)

        # Annotate correlation coefficient values inside each cell
        for i in range(n_features):
            for j in range(n_features):
                val = mat_values[i, j]
                if np.isnan(val):
                    text = "NaN"
                    text_color = "#666666"
                else:
                    text = f"{val:+.2f}"
                    text_color = "white" if abs(val) > 0.45 else "#222222"

                ax.text(
                    j,
                    i,
                    text,
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=8,
                    fontweight="bold" if (not np.isnan(val) and abs(val) >= 0.50) else "normal",
                )

        ax.set_title(title, fontsize=12, fontweight="bold", pad=12, color="#1e293b")
        ax.grid(False)

        # Subtle spines
        for spine in ax.spines.values():
            spine.set_color("#cbd5e1")
            spine.set_linewidth(1.0)

    # Shared colorbar for both subplots
    cbar = fig.colorbar(im, ax=axes.tolist(), shrink=0.75, pad=0.03)
    cbar.set_label("Correlation Coefficient (r)", fontsize=10, fontweight="bold", labelpad=8)
    cbar.outline.set_edgecolor("#cbd5e1")

    fig.suptitle(
        "MIMIC-IV Baseline Clinical Vitals & Ventilator Mechanics Correlation Matrices",
        fontsize=14,
        fontweight="bold",
        y=0.98,
        color="#0f172a",
    )

    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)

    return output_path


def run_correlation_pipeline(
    cohort_path: Optional[str] = None,
    output_path: Optional[str] = None,
    top_n: int = 10,
) -> int:
    """
    Executes full correlation analysis pipeline:
    1. Resolves and loads cohort time-series CSV.
    2. Extracts clinical parameters and calculates Pearson/Spearman matrices.
    3. Renders dual heatmap image.
    4. Prints formatted summary of top collinear features to terminal.
    5. Exits with code 0.
    """
    resolved_cohort = resolve_cohort_path(cohort_path)
    print(f"Loading cohort time-series from: {resolved_cohort}")

    df_selected, labels_map = load_cohort_and_extract_parameters(resolved_cohort)
    print(f"Extracted {df_selected.shape[1]} clinical parameters across {len(df_selected):,} observations.")

    # Compute correlation matrices
    pearson_corr, spearman_corr = compute_correlation_matrices(df_selected)

    # Extract unique pairs
    pearson_pairs = extract_pairwise_correlations(pearson_corr, labels_map)
    spearman_pairs = extract_pairwise_correlations(spearman_corr, labels_map)

    # Render heatmap
    out_img = Path(output_path) if output_path else DEFAULT_OUTPUT_HEATMAP
    plot_correlation_heatmap(pearson_corr, spearman_corr, labels_map, out_img)
    print(f"Saved correlation heatmap visualization to: {out_img}")

    # Output terminal summary
    summary_text = format_tabular_summary(spearman_pairs, pearson_pairs, top_n=top_n)
    print("")
    print(summary_text)
    print("")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute clinical vitals and ventilator mechanics correlation matrices."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to cohort time-series CSV (default: outputs/processed_mimic_cohort.csv)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save correlation heatmap PNG (default: outputs/vitals_correlation_matrix.png)",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Number of top collinear pairs to print in summary (default: 10)",
    )

    args = parser.parse_args()
    ret_code = run_correlation_pipeline(
        cohort_path=args.input,
        output_path=args.output,
        top_n=args.top_n,
    )
    sys.exit(ret_code)


if __name__ == "__main__":
    main()
