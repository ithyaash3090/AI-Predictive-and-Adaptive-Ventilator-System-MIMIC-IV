"""
Multicollinearity & Variance Inflation Factor (VIF) Audit for Temporal Clinical Features.

Evaluates collinearity across raw physiological signals, 3-hour rolling statistics,
and 3-hour delta/slope features, flagging redundant predictors (VIF > 10).

Week 4 Task 4.9 (Issue #102) - Assigned to @bhashinimanju640-star.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.trainer import (
    assemble_temporal_features,
    is_forbidden_feature,
)

DEFAULT_RESP_COHORT = PROJECT_ROOT / "outputs" / "respiratory_cohort.csv"
DEFAULT_FULL_COHORT = PROJECT_ROOT / "outputs" / "processed_mimic_cohort.csv"
DEFAULT_REPORT_OUT = PROJECT_ROOT / "outputs" / "vif_analysis_report.md"


def classify_vif_severity(vif_value: float) -> str:
    """Classify Variance Inflation Factor magnitude into collinearity tiers."""
    if not np.isfinite(vif_value) or vif_value > 10.0:
        return "High (> 10)"
    if vif_value >= 5.0:
        return "Moderate (5 - 10)"
    return "Low (< 5)"


def compute_vif_table(
    df: pd.DataFrame,
    feature_cols: Optional[Sequence[str]] = None,
    cap_vif: float = 9999.99,
) -> pd.DataFrame:
    """
    Compute Variance Inflation Factor (VIF = 1 / (1 - R^2)) for numeric non-constant
    features using median imputation.
    """
    if feature_cols is None:
        candidates = [
            c for c in df.select_dtypes(include=[np.number]).columns
            if not is_forbidden_feature(c) and c != "hour_from_intime"
        ]
    else:
        candidates = [c for c in feature_cols if c in df.columns]

    non_constant = [c for c in candidates if df[c].nunique(dropna=True) > 1]
    if len(non_constant) < 2:
        return pd.DataFrame(columns=["feature", "vif", "r_squared", "collinearity_tier"])

    imputer = SimpleImputer(strategy="median")
    X = imputer.fit_transform(df[non_constant].to_numpy(dtype=float))
    # Re-filter if imputation collapsed variance
    stds = np.std(X, axis=0)
    keep_idx = [i for i, s in enumerate(stds) if s > 1e-12]
    non_constant = [non_constant[i] for i in keep_idx]
    X = X[:, keep_idx]

    if len(non_constant) < 2:
        return pd.DataFrame(columns=["feature", "vif", "r_squared", "collinearity_tier"])

    rows: List[Dict[str, object]] = []
    lr = LinearRegression()
    for idx, col in enumerate(non_constant):
        y_col = X[:, idx]
        X_other = np.delete(X, idx, axis=1)
        lr.fit(X_other, y_col)
        r2 = float(lr.score(X_other, y_col))
        r2_clipped = min(max(r2, 0.0), 1.0)
        if 1.0 - r2_clipped <= 1e-8:
            vif = float(cap_vif)
        else:
            vif = min(float(1.0 / (1.0 - r2_clipped)), float(cap_vif))
        rows.append({
            "feature": col,
            "vif": round(vif, 3),
            "r_squared": round(r2_clipped, 6),
            "collinearity_tier": classify_vif_severity(vif),
        })

    out_df = pd.DataFrame(rows).sort_values(by="vif", ascending=False).reset_index(drop=True)
    return out_df


def format_vif_markdown_report(vif_df: pd.DataFrame) -> str:
    """Render clean zero-emoji Markdown summary report of VIF scores."""
    total = int(len(vif_df))
    high_cnt = int((vif_df["vif"] > 10.0).sum()) if total else 0
    mod_cnt = int(((vif_df["vif"] >= 5.0) & (vif_df["vif"] <= 10.0)).sum()) if total else 0
    low_cnt = int((vif_df["vif"] < 5.0).sum()) if total else 0

    lines = [
        "# Temporal Feature Collinearity & Variance Inflation Factor (VIF) Audit",
        "",
        "## Summary",
        "",
        f"- **Total Audited Features**: `{total}`",
        f"- **High Collinearity (`VIF > 10`)**: `{high_cnt}`",
        f"- **Moderate Collinearity (`5 <= VIF <= 10`)**: `{mod_cnt}`",
        f"- **Low Collinearity (`VIF < 5`)**: `{low_cnt}`",
        "",
        "## Feature VIF Rankings",
        "",
        "| Feature | VIF | R-Squared | Collinearity Tier |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for _, row in vif_df.iterrows():
        lines.append(
            f"| `{row['feature']}` | {row['vif']:.3f} | {row['r_squared']:.4f} | {row['collinearity_tier']} |"
        )
    lines.append("")
    return "\n".join(lines)


def run_vif_analysis(
    cohort_path: Optional[Path] = None,
    output_md: Path = DEFAULT_REPORT_OUT,
    window_hours: int = 3,
) -> pd.DataFrame:
    """Execute temporal feature assembly + VIF computation and persist Markdown report."""
    src_path = cohort_path
    if src_path is None:
        src_path = DEFAULT_RESP_COHORT if DEFAULT_RESP_COHORT.is_file() else DEFAULT_FULL_COHORT
    df_raw = pd.read_csv(src_path)
    df_temporal = assemble_temporal_features(df_raw, window_hours=window_hours)

    vif_df = compute_vif_table(df_temporal)
    report_md = format_vif_markdown_report(vif_df)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(report_md, encoding="utf-8")
    return vif_df


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Compute VIF collinearity audit on temporal clinical features.")
    parser.add_argument("--cohort-path", type=Path, default=None, help="Input cohort CSV path.")
    parser.add_argument("--output-md", type=Path, default=DEFAULT_REPORT_OUT, help="Output Markdown report path.")
    parser.add_argument("--window-hours", type=int, default=3, help="Temporal rolling/delta window hours.")
    args = parser.parse_args(argv)

    vif_df = run_vif_analysis(
        cohort_path=args.cohort_path,
        output_md=args.output_md,
        window_hours=args.window_hours,
    )
    high_cnt = int((vif_df["vif"] > 10.0).sum()) if not vif_df.empty else 0
    print(f"[PASS] Audited {len(vif_df)} features ({high_cnt} with VIF > 10). Report saved to {args.output_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
