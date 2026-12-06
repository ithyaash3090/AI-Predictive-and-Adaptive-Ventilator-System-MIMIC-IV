"""
Out-of-Fold (OOF) Prediction Aggregator and Persistence Helper.
Aggregates out-of-fold probability predictions across models by row index,
validates zero missing rows and strict [0.0, 1.0] probability bounds, enforces
deterministic sorting by (stay_id, hour_from_intime), and persists aligned
CSV and JSON prediction artifacts cleanly.

Assigned for Week 5 Task 5.11 (Issue #126) - Assigned to @mithunkarthik07.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

DEFAULT_CSV_OUTPUT = Path("outputs") / "oof_predictions_aligned.csv"
DEFAULT_JSON_OUTPUT = Path("outputs") / "oof_predictions_summary.json"

OOFModelInput = Union[
    pd.Series,
    np.ndarray,
    Sequence[float],
    Sequence[Tuple[Sequence[int], Sequence[float]]],
]


def _assemble_model_oof_array(
    n_rows: int,
    cohort_index: pd.Index,
    model_name: str,
    oof_data: OOFModelInput,
) -> np.ndarray:
    """
    Normalizes either a full-length Series/array or a sequence of per-fold
    (val_indices, val_probs) pairs into a 1D float64 array aligned to `cohort_index`.
    """
    if isinstance(oof_data, pd.Series):
        if len(oof_data) != n_rows:
            raise ValueError(
                f"Model '{model_name}' OOF Series length ({len(oof_data)}) "
                f"does not match cohort rows ({n_rows})."
            )
        reindexed = oof_data.reindex(cohort_index)
        return reindexed.to_numpy(dtype=np.float64)

    if isinstance(oof_data, np.ndarray):
        arr = np.asarray(oof_data, dtype=np.float64)
        if arr.ndim != 1 or len(arr) != n_rows:
            raise ValueError(
                f"Model '{model_name}' OOF array shape {arr.shape} does not match ({n_rows},)."
            )
        return arr

    # Check if oof_data is a list/tuple of (val_indices, val_probs) fold tuples
    seq = list(oof_data)
    if len(seq) > 0 and isinstance(seq[0], (tuple, list)) and len(seq[0]) == 2:
        assembled = np.full(n_rows, np.nan, dtype=np.float64)
        seen_positions = np.zeros(n_rows, dtype=bool)

        for fold_idx, (val_indices, val_probs) in enumerate(seq):
            idx_arr = np.asarray(val_indices, dtype=int)
            prob_arr = np.asarray(val_probs, dtype=np.float64)
            if len(idx_arr) != len(prob_arr):
                raise ValueError(
                    f"Model '{model_name}' fold {fold_idx} index/prob length mismatch: "
                    f"{len(idx_arr)} vs {len(prob_arr)}."
                )
            if np.any((idx_arr < 0) | (idx_arr >= n_rows)):
                raise IndexError(
                    f"Model '{model_name}' fold {fold_idx} contains out-of-bounds row indices."
                )
            if np.any(seen_positions[idx_arr]):
                raise ValueError(
                    f"Model '{model_name}' fold {fold_idx} has duplicate row assignments."
                )
            seen_positions[idx_arr] = True
            assembled[idx_arr] = prob_arr
        return assembled

    # Plain 1D sequence of floats
    arr = np.asarray(seq, dtype=np.float64)
    if arr.ndim != 1 or len(arr) != n_rows:
        raise ValueError(
            f"Model '{model_name}' OOF sequence length ({len(arr)}) "
            f"does not match cohort rows ({n_rows})."
        )
    return arr


def validate_probability_array(probs: np.ndarray, model_name: str) -> None:
    """
    Validates that `probs` contains no NaNs/infs and every value lies strictly in [0.0, 1.0].
    """
    if np.any(np.isnan(probs)):
        missing_cnt = int(np.isnan(probs).sum())
        raise ValueError(
            f"Model '{model_name}' has {missing_cnt} missing/NaN OOF prediction(s)."
        )
    if not np.all(np.isfinite(probs)):
        raise ValueError(f"Model '{model_name}' contains non-finite OOF prediction(s).")
    if np.any((probs < 0.0) | (probs > 1.0)):
        min_p = float(np.min(probs))
        max_p = float(np.max(probs))
        raise ValueError(
            f"Model '{model_name}' predictions violate [0, 1] probability bounds "
            f"(observed min={min_p:.6f}, max={max_p:.6f})."
        )


def aggregate_oof_predictions(
    df_cohort: pd.DataFrame,
    model_oof_predictions: Mapping[str, OOFModelInput],
    prob_prefix: str = "pred_prob_",
) -> pd.DataFrame:
    """
    Aggregates out-of-fold model probability predictions onto `df_cohort` by row index,
    validates zero missing rows and [0, 1] probability bounds, and returns a
    deterministically sorted DataFrame by (stay_id, hour_from_intime).
    """
    if df_cohort.empty:
        raise ValueError("Input cohort DataFrame must not be empty.")
    if not model_oof_predictions:
        raise ValueError("model_oof_predictions mapping must not be empty.")
    for required_col in ("stay_id", "hour_from_intime"):
        if required_col not in df_cohort.columns:
            raise KeyError(f"Input cohort DataFrame missing required column: '{required_col}'")

    result = df_cohort.copy()
    n_rows = len(result)

    for model_name, oof_data in model_oof_predictions.items():
        probs = _assemble_model_oof_array(n_rows, result.index, model_name, oof_data)
        validate_probability_array(probs, model_name)
        result[f"{prob_prefix}{model_name}"] = probs

    # Deterministic sort by (stay_id, hour_from_intime)
    result = result.sort_values(
        by=["stay_id", "hour_from_intime"],
        kind="mergesort",
    ).reset_index(drop=True)
    return result


def save_prediction_artifacts(
    df_predictions: pd.DataFrame,
    csv_path: Union[str, Path] = DEFAULT_CSV_OUTPUT,
    json_path: Optional[Union[str, Path]] = DEFAULT_JSON_OUTPUT,
    prob_prefix: str = "pred_prob_",
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Validates aligned prediction DataFrame and persists CSV and JSON summary artifacts.
    Returns summary dictionary with saved file paths and per-model statistics.
    """
    if df_predictions.empty:
        raise ValueError("Cannot persist empty predictions DataFrame.")

    for required_col in ("stay_id", "hour_from_intime"):
        if required_col not in df_predictions.columns:
            raise KeyError(f"Predictions DataFrame missing required column: '{required_col}'")

    prob_cols = [c for c in df_predictions.columns if c.startswith(prob_prefix)]
    if not prob_cols:
        raise ValueError(f"No probability columns starting with '{prob_prefix}' found.")

    for col in prob_cols:
        arr = pd.to_numeric(df_predictions[col], errors="coerce").to_numpy(dtype=np.float64)
        validate_probability_array(arr, col)

    # Ensure deterministic ordering before writing
    df_out = df_predictions.sort_values(
        by=["stay_id", "hour_from_intime"],
        kind="mergesort",
    ).reset_index(drop=True)

    csv_file = Path(csv_path)
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(csv_file, index=False)

    model_stats: Dict[str, Dict[str, float]] = {}
    for col in prob_cols:
        s = df_out[col]
        model_stats[col] = {
            "min": float(s.min()),
            "mean": float(s.mean()),
            "median": float(s.median()),
            "max": float(s.max()),
            "positive_rate_at_0_5": float((s >= 0.5).mean()),
        }

    summary_payload: Dict[str, Any] = {
        "rows": int(len(df_out)),
        "unique_stays": int(df_out["stay_id"].nunique()),
        "unique_patients": int(df_out["subject_id"].nunique()) if "subject_id" in df_out.columns else None,
        "prediction_columns": prob_cols,
        "model_statistics": model_stats,
        "csv_path": str(csv_file),
        "metadata": metadata or {},
    }

    if json_path is not None:
        json_file = Path(json_path)
        json_file.parent.mkdir(parents=True, exist_ok=True)
        summary_payload["json_path"] = str(json_file)
        json_file.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    return summary_payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Aggregate and persist aligned OOF prediction artifacts."
    )
    parser.add_argument("--input", type=str, required=True, help="Input predictions CSV path.")
    parser.add_argument("--csv-output", type=str, default=str(DEFAULT_CSV_OUTPUT), help="Aligned CSV output path.")
    parser.add_argument("--json-output", type=str, default=str(DEFAULT_JSON_OUTPUT), help="JSON summary output path.")
    args = parser.parse_args()

    df_in = pd.read_csv(args.input, low_memory=False)
    summary = save_prediction_artifacts(
        df_in,
        csv_path=args.csv_output,
        json_path=args.json_output,
    )
    print(f"Saved aligned predictions ({summary['rows']:,} rows) to {summary['csv_path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
