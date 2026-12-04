"""
End-to-End Dataset Build Orchestrator for MIMIC-IV Ventilator System.

Coordinates cohort loading, raw event extraction, quality control filtering,
gapless causal hourly alignment, deterioration labeling, respiratory sub-cohort
filtering, and schema contract validation.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.extractor import MimicIvExtractor
from src.data.schemas import validate_cohort_dataframe

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_BASE_DIR = PROJECT_ROOT / "mimic-iv-demo-dataset" / "mimic-iv-clinical-database-demo-2.2"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "processed_mimic_cohort.csv"


def filter_respiratory_subcohort(df_labeled: pd.DataFrame) -> pd.DataFrame:
    """
    Filters a labeled hourly cohort to stays exhibiting confirmed respiratory
    pathology flags (Respiratory Failure, ARDS, Pneumonia, or COPD).
    """
    resp_flags = [
        col for col in (
            "has_respiratory_failure",
            "has_ards",
            "has_pneumonia",
            "has_copd",
        )
        if col in df_labeled.columns
    ]
    if not resp_flags or df_labeled.empty:
        return df_labeled.iloc[0:0].copy()

    mask = df_labeled[resp_flags].fillna(0).sum(axis=1) > 0
    sub = df_labeled[mask].copy()
    sub["is_respiratory_cohort"] = 1
    return sub.reset_index(drop=True)


def run_dataset_pipeline(
    base_dir: Union[str, Path] = DEFAULT_BASE_DIR,
    output_path: Optional[Union[str, Path]] = DEFAULT_OUTPUT_PATH,
    respiratory_output_path: Optional[Union[str, Path]] = None,
    lookahead_hours: int = 4,
    min_age: int = 18,
    min_los_hours: float = 4.0,
    min_hourly_intervals: int = 3,
    ffill_limit: int = 6,
    bfill_limit: int = 0,
    strict_bounds: bool = False,
    extractor: Optional[MimicIvExtractor] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Executes the full dataset build pipeline and returns (df_labeled, pipeline_summary).

    Stages:
    1. Load ICU cohort demographics and admission comorbidity flags.
    2. Extract chartevents and labevents for active cohort stays.
    3. Apply patient exclusion and telemetry quality control (QC) filters.
    4. Align observations onto a gapless, strictly causal hourly time grid.
    5. Label acute respiratory deterioration events over the lookahead window.
    6. Validate cohort DataFrame conformity via src/data/schemas.py.
    7. Persist processed CSV output (and optional respiratory sub-cohort CSV).
    """
    extractor = extractor or MimicIvExtractor(base_dir=str(base_dir))

    # Stage 1: Load Cohort & Comorbidities
    cohort = extractor.load_cohort()
    df_diag = extractor.load_comorbidities()

    stay_ids = cohort["stay_id"].unique()
    subject_ids = cohort["subject_id"].unique()

    # Stage 2: Extract Clinical Telemetry & Labs
    df_chart = extractor.extract_chartevents(stay_ids)
    df_lab = extractor.extract_labevents(subject_ids)

    # Stage 3: Patient Exclusion & Quality Control Attrition Filtering
    filtered_cohort, attrition_report = extractor.apply_quality_control_filters(
        cohort=cohort,
        df_chart=df_chart,
        min_age=min_age,
        min_los_hours=min_los_hours,
        min_hourly_intervals=min_hourly_intervals,
    )
    if filtered_cohort.empty:
        raise ValueError("Dataset build aborted: all stays excluded by quality control filters.")

    # Stage 4: Gapless Causal Hourly Time-Series Alignment
    df_ts = extractor.build_hourly_timeseries(
        filtered_cohort,
        df_chart,
        df_lab,
        df_diag,
        ffill_limit=ffill_limit,
        bfill_limit=bfill_limit,
    )

    for col in ("ph", "paco2", "pao2", "lactate"):
        if col not in df_ts.columns:
            df_ts[col] = float("nan")

    # Stage 5: Deterioration Event Labeling & Distribution Audit
    df_labeled = extractor.label_respiratory_deterioration(df_ts, lookahead_hours=lookahead_hours)
    label_audit = MimicIvExtractor.audit_label_distribution(df_labeled)

    # Stage 6: Schema Contract Validation
    schema_valid, schema_report = validate_cohort_dataframe(
        df_labeled,
        require_targets=True,
        strict_bounds=strict_bounds,
    )
    if not schema_valid:
        raise ValueError(f"Processed cohort failed schema contract validation: {schema_report.get('errors')}")

    # Stage 7: Persist Processed Artifacts
    saved_paths = {}
    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        df_labeled.to_csv(out_file, index=False)
        saved_paths["processed_cohort"] = str(out_file)
        logger.info("Saved processed MIMIC-IV cohort dataset to %s", out_file)

    df_resp = filter_respiratory_subcohort(df_labeled)
    if respiratory_output_path is not None and not df_resp.empty:
        resp_file = Path(respiratory_output_path)
        resp_file.parent.mkdir(parents=True, exist_ok=True)
        df_resp.to_csv(resp_file, index=False)
        saved_paths["respiratory_cohort"] = str(resp_file)
        logger.info("Saved respiratory sub-cohort dataset to %s", resp_file)

    pipeline_summary: Dict[str, Any] = {
        "rows": int(len(df_labeled)),
        "columns": int(len(df_labeled.columns)),
        "respiratory_rows": int(len(df_resp)),
        "respiratory_stays": int(df_resp["stay_id"].nunique()) if not df_resp.empty else 0,
        "attrition": attrition_report,
        "label_audit": label_audit,
        "schema_validation": {
            "valid": schema_valid,
            "warnings_count": len(schema_report.get("warnings", [])),
            "outlier_counts": schema_report.get("outlier_counts", {}),
        },
        "saved_paths": saved_paths,
    }

    return df_labeled, pipeline_summary


def main() -> int:
    """Runs the default end-to-end dataset orchestrator and prints concise summary."""
    df_labeled, summary = run_dataset_pipeline(
        base_dir=DEFAULT_BASE_DIR,
        output_path=DEFAULT_OUTPUT_PATH,
    )
    attrition = summary["attrition"]
    audit = summary["label_audit"]

    print("=" * 72)
    print("MIMIC-IV DATASET BUILD ORCHESTRATOR SUMMARY")
    print("=" * 72)
    print(f"Processed Rows         : {summary['rows']:,}")
    print(f"Total Columns          : {summary['columns']}")
    print(f"Cohort Stays Retention : {attrition['initial_stays']} -> {attrition['final_stays']} stays ({attrition['final_patients']} patients)")
    print(f"Positive Deterioration : {audit['positive_prevalence']:.2%} ({audit['positive_count']:,} / {audit['total_rows']:,})")
    print(f"Schema Contract Check  : {'PASS' if summary['schema_validation']['valid'] else 'FAIL'}")
    print(f"Output CSV             : {summary['saved_paths'].get('processed_cohort', 'N/A')}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
