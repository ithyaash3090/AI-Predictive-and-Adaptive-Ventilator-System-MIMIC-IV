"""
Strictly Causal Temporal Delta and Rate-of-Change Slope Feature Generator.
Computes per-stay 3-hour differences and hourly slopes ordered chronologically
by `hour_from_intime` without crossing ICU stay boundaries or using future data.

Week 4 Task 4.7 (Issue #100) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

DEFAULT_DELTA_COLUMNS: Tuple[str, ...] = (
    "spo2",
    "fio2",
    "rox_index",
    "driving_pressure",
)

ROX_DP_DELTA_COLUMNS: Tuple[str, ...] = (
    "rox_index",
    "driving_pressure",
)


def get_delta_feature_names(
    columns: Optional[Iterable[str]] = None,
    window_hours: int = 3,
) -> List[str]:
    """Return ordered list of delta and slope feature names for given columns."""
    cols = list(columns) if columns is not None else list(DEFAULT_DELTA_COLUMNS)
    names: List[str] = []
    for col in cols:
        names.append(f"{col}_delta_{window_hours}h")
        names.append(f"{col}_slope_{window_hours}h")
    return names


def compute_causal_delta_and_slope(
    sorted_df: pd.DataFrame,
    col: str,
    stay_col: str = "stay_id",
    time_col: str = "hour_from_intime",
    window_hours: int = 3,
    fill_value: Optional[float] = 0.0,
) -> Tuple[pd.Series, pd.Series]:
    """
    Compute strictly causal stay-grouped delta and hourly slope for one signal column.
    Requires `sorted_df` to be ordered chronologically within each `stay_id`.
    """
    lag = max(1, int(window_hours) - 1)
    grouped = sorted_df.groupby(stay_col, sort=False)

    numeric_col = pd.to_numeric(sorted_df[col], errors="coerce")
    delta = numeric_col.groupby(sorted_df[stay_col], sort=False).diff(periods=lag)

    if time_col in sorted_df.columns:
        dt = grouped[time_col].diff(periods=lag)
        safe_dt = dt.where(dt > 0, np.nan)
    else:
        safe_dt = pd.Series(float(lag), index=sorted_df.index)

    slope = (delta / safe_dt).replace([np.inf, -np.inf], np.nan)
    if fill_value is not None:
        delta = delta.fillna(fill_value)
        slope = slope.fillna(fill_value)
    return delta, slope


def add_delta_features(
    df: pd.DataFrame,
    columns: Optional[Iterable[str]] = None,
    window_hours: int = 3,
    stay_col: str = "stay_id",
    time_col: str = "hour_from_intime",
    fill_value: Optional[float] = 0.0,
) -> pd.DataFrame:
    """
    Generate strictly causal `<col>_delta_{window_hours}h` and `<col>_slope_{window_hours}h`
    features grouped by `stay_id`, preserving original DataFrame row order and index.
    """
    if window_hours < 2:
        raise ValueError(f"window_hours must be >= 2 for delta calculation, got {window_hours}")
    if stay_col not in df.columns:
        raise KeyError(f"Input DataFrame must contain '{stay_col}' column.")

    target_cols = list(columns) if columns is not None else list(DEFAULT_DELTA_COLUMNS)
    present_cols = [c for c in target_cols if c in df.columns]

    result = df.copy()
    if df.empty or not present_cols:
        for col in present_cols:
            result[f"{col}_delta_{window_hours}h"] = np.nan if fill_value is None else fill_value
            result[f"{col}_slope_{window_hours}h"] = np.nan if fill_value is None else fill_value
        return result

    sort_keys = [stay_col, time_col] if time_col in df.columns else [stay_col]
    sorted_df = df.sort_values(by=sort_keys, kind="mergesort")

    for col in present_cols:
        delta_s, slope_s = compute_causal_delta_and_slope(
            sorted_df,
            col=col,
            stay_col=stay_col,
            time_col=time_col,
            window_hours=window_hours,
            fill_value=fill_value,
        )
        result[f"{col}_delta_{window_hours}h"] = delta_s.reindex(df.index)
        result[f"{col}_slope_{window_hours}h"] = slope_s.reindex(df.index)

    return result


def add_rox_and_driving_pressure_deltas(
    df: pd.DataFrame,
    window_hours: int = 3,
    stay_col: str = "stay_id",
    time_col: str = "hour_from_intime",
    fill_value: Optional[float] = 0.0,
) -> pd.DataFrame:
    """
    Compute causal delta and hourly slope features specifically for ROX Index
    and Driving Pressure using the shared delta/slope helper.
    """
    return add_delta_features(
        df,
        columns=ROX_DP_DELTA_COLUMNS,
        window_hours=window_hours,
        stay_col=stay_col,
        time_col=time_col,
        fill_value=fill_value,
    )


generate_delta_features = add_delta_features
