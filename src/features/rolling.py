"""
Strictly Causal Rolling Mean and Standard Deviation Feature Generator.
Computes per-stay rolling window statistics (default 3-hour window) ordered
chronologically by `hour_from_intime` so rolling windows never cross patient
or ICU stay boundaries and never leak future timestamps.

Assigned for Week 4 Task 4.3 (Issue #96) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

DEFAULT_ROLLING_COLUMNS: Tuple[str, ...] = (
    "spo2",
    "heart_rate",
    "respiratory_rate",
    "pf_ratio",
    "sf_ratio",
    "driving_pressure",
)


def get_rolling_feature_names(
    columns: Optional[Iterable[str]] = None,
    window_hours: int = 3,
) -> List[str]:
    """
    Returns ordered list of generated rolling mean and std column names
    for the given columns and window size.
    """
    cols = list(columns) if columns is not None else list(DEFAULT_ROLLING_COLUMNS)
    names: List[str] = []
    for col in cols:
        names.append(f"{col}_roll{window_hours}h_mean")
        names.append(f"{col}_roll{window_hours}h_std")
    return names


def generate_rolling_features(
    df: pd.DataFrame,
    columns: Optional[Iterable[str]] = None,
    window_hours: int = 3,
    min_periods: int = 1,
    fillna_single_obs_std: bool = True,
) -> pd.DataFrame:
    """
    Generates strictly causal rolling mean and standard deviation features
    grouped by `stay_id` and ordered chronologically by `hour_from_intime`.

    Parameters
    ----------
    df : pd.DataFrame
        Hourly ICU time-series DataFrame containing `stay_id` (and `hour_from_intime`
        for chronological ordering).
    columns : Iterable[str], optional
        Target physiological signal columns. Defaults to DEFAULT_ROLLING_COLUMNS.
    window_hours : int, default=3
        Causal lookback window length in rows/hours (>= 1).
    min_periods : int, default=1
        Minimum non-null observations required in window to compute statistic (>= 1).
    fillna_single_obs_std : bool, default=True
        If True, sets rolling std to 0.0 when a window has exactly 1 valid observation
        (so roll_mean is non-null but sample std ddof=1 is undefined).

    Returns
    -------
    pd.DataFrame
        Copy of `df` with `<col>_roll{window_hours}h_mean` and
        `<col>_roll{window_hours}h_std` columns added, preserving original index.
    """
    if window_hours < 1:
        raise ValueError(f"window_hours must be >= 1, got {window_hours}")
    if min_periods < 1:
        raise ValueError(f"min_periods must be >= 1, got {min_periods}")
    if "stay_id" not in df.columns:
        raise KeyError("Input DataFrame must contain 'stay_id' column.")

    target_cols = list(columns) if columns is not None else list(DEFAULT_ROLLING_COLUMNS)
    present_cols = [c for c in target_cols if c in df.columns]

    result = df.copy()
    if df.empty or not present_cols:
        for col in present_cols:
            result[f"{col}_roll{window_hours}h_mean"] = np.nan
            result[f"{col}_roll{window_hours}h_std"] = np.nan
        return result

    # Sort strictly by stay_id and hour_from_intime (stable mergesort) for causal ordering
    sort_keys = ["stay_id", "hour_from_intime"] if "hour_from_intime" in df.columns else ["stay_id"]
    sorted_df = df.sort_values(by=sort_keys, kind="mergesort")

    for col in present_cols:
        numeric_col = pd.to_numeric(sorted_df[col], errors="coerce")
        # Re-bind numeric series with stay_id grouping
        rolled = numeric_col.groupby(sorted_df["stay_id"], sort=False).rolling(
            window=window_hours,
            min_periods=min_periods,
        )

        roll_mean = rolled.mean().droplevel(0)
        roll_std = rolled.std(ddof=1).droplevel(0)

        if fillna_single_obs_std:
            single_obs_mask = roll_mean.notna() & roll_std.isna()
            roll_std = roll_std.where(~single_obs_mask, 0.0)

        mean_name = f"{col}_roll{window_hours}h_mean"
        std_name = f"{col}_roll{window_hours}h_std"

        # Assign back aligned on original DataFrame index
        result.loc[sorted_df.index, mean_name] = roll_mean.values
        result.loc[sorted_df.index, std_name] = roll_std.values

    return result
