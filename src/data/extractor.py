"""
MIMIC-IV Clinical Data Pipeline for Predictive and Adaptive Ventilation System.
Extracts, aligns, and processes ICU stays, chart events, lab events, and diagnoses.
"""

import os
import pandas as pd
import numpy as np
from datetime import timedelta
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Standard Item IDs in MIMIC-IV Chartevents
CHART_ITEMS = {
    220045: ("heart_rate", "bpm"),
    220210: ("respiratory_rate", "insp/min"),
    220277: ("spo2", "%"),
    220052: ("map_art", "mmHg"),
    220181: ("map_nbp", "mmHg"),
    223835: ("fio2", "%"),
    220339: ("peep_set", "cmH2O"),
    224700: ("peep_total", "cmH2O"),
    224684: ("tidal_volume_set", "mL"),
    224685: ("tidal_volume_obs", "mL"),
    224695: ("peak_insp_pressure", "cmH2O"),
    224696: ("plateau_pressure", "cmH2O"),
    224687: ("minute_volume", "L/min"),
}

# Standard Lab Item IDs in MIMIC-IV Labevents
LAB_ITEMS = {
    50821: "pao2",        # Blood Gas pO2 (mmHg)
    50818: "paco2",       # Blood Gas pCO2 (mmHg)
    50820: "ph",          # Blood Gas pH
    50813: "lactate",     # Blood Gas Lactate (mmol/L)
}

class MimicIvExtractor:
    def __init__(self, base_dir="mimic-iv-demo-dataset/mimic-iv-clinical-database-demo-2.2"):
        self.base_dir = base_dir
        self.hosp_dir = os.path.join(base_dir, "hosp")
        self.icu_dir = os.path.join(base_dir, "icu")

    def _csv_path(self, folder, name):
        # MIMIC-IV demo stores table at folder/name.csv/name.csv or folder/name.csv
        p1 = os.path.join(folder, f"{name}.csv", f"{name}.csv")
        if os.path.exists(p1):
            return p1
        p2 = os.path.join(folder, f"{name}.csv")
        if os.path.exists(p2):
            return p2
        raise FileNotFoundError(f"Could not find table {name} in {folder}")

    def load_cohort(self):
        """Loads patients, admissions, and ICU stays."""
        logger.info("Loading patient demographics and ICU admissions...")
        df_patients = pd.read_csv(self._csv_path(self.hosp_dir, "patients"))
        df_admissions = pd.read_csv(self._csv_path(self.hosp_dir, "admissions"))
        df_icustays = pd.read_csv(self._csv_path(self.icu_dir, "icustays"))

        # Datetime conversions
        df_admissions['admittime'] = pd.to_datetime(df_admissions['admittime'])
        df_admissions['dischtime'] = pd.to_datetime(df_admissions['dischtime'])
        df_icustays['intime'] = pd.to_datetime(df_icustays['intime'])
        df_icustays['outtime'] = pd.to_datetime(df_icustays['outtime'])

        # Merge ICU stays with demographics
        cohort = df_icustays.merge(df_patients, on='subject_id', how='inner')
        cohort = cohort.merge(
            df_admissions[['hadm_id', 'admission_type', 'hospital_expire_flag']],
            on='hadm_id',
            how='left'
        )

        # Estimate patient Predicted Body Weight (PBW) based on gender and standard height approximation
        # Male PBW = 50 + 0.91 * (height_cm - 152.4) [Default male ht ~ 175cm -> 70.5kg]
        # Female PBW = 45.5 + 0.91 * (height_cm - 152.4) [Default female ht ~ 162cm -> 54.2kg]
        cohort['pbw_kg'] = np.where(cohort['gender'] == 'M', 70.0, 56.0)
        
        logger.info(f"Loaded cohort: {len(cohort)} ICU stays across {cohort['subject_id'].nunique()} patients.")
        return cohort

    def load_comorbidities(self):
        """Loads ICD diagnoses and maps clinical flags (ARDS, Sepsis, COPD, Pneumonia, Resp Failure)."""
        logger.info("Loading diagnoses and comorbidity flags...")
        df_diag = pd.read_csv(self._csv_path(self.hosp_dir, "diagnoses_icd"))
        df_d_diag = pd.read_csv(self._csv_path(self.hosp_dir, "d_icd_diagnoses"))

        diag_merged = df_diag.merge(df_d_diag, on=['icd_code', 'icd_version'], how='left')
        diag_merged['title_lower'] = diag_merged['long_title'].str.lower().fillna('')

        # Create comorbidity flags by subject_id / hadm_id
        diag_agg = diag_merged.groupby('hadm_id').apply(lambda g: pd.Series({
            'has_respiratory_failure': int(g['title_lower'].str.contains('respiratory failure').any()),
            'has_ards': int(g['title_lower'].str.contains('ards|acute respiratory distress').any()),
            'has_pneumonia': int(g['title_lower'].str.contains('pneumonia').any()),
            'has_copd': int(g['title_lower'].str.contains('chronic obstructive pulmonary|copd|emphysema').any()),
            'has_sepsis': int(g['title_lower'].str.contains('sepsis|septic shock').any()),
            'total_diagnoses': len(g)
        })).reset_index()

        return diag_agg

    def extract_chartevents(self, stay_ids):
        """Extracts vital signs and ventilator parameters for the cohort."""
        logger.info("Extracting chartevents for cohort...")
        csv_path = self._csv_path(self.icu_dir, "chartevents")
        
        chunks = []
        for chunk in pd.read_csv(
            csv_path,
            usecols=['subject_id', 'hadm_id', 'stay_id', 'charttime', 'itemid', 'valuenum', 'valueuom'],
            chunksize=100000
        ):
            subset = chunk[chunk['itemid'].isin(CHART_ITEMS.keys()) & chunk['stay_id'].isin(stay_ids)]
            if len(subset) > 0:
                chunks.append(subset)

        if not chunks:
            return pd.DataFrame()

        df_chart = pd.concat(chunks, ignore_index=True)
        df_chart['charttime'] = pd.to_datetime(df_chart['charttime'])
        df_chart['item_name'] = df_chart['itemid'].map(lambda x: CHART_ITEMS[x][0])

        # Normalization and sanity clipping
        # FiO2: sometimes entered as fraction (0.21 - 1.0) and sometimes percentage (21 - 100)
        fio2_mask = df_chart['item_name'] == 'fio2'
        df_chart.loc[fio2_mask & (df_chart['valuenum'] > 1.0), 'valuenum'] = df_chart.loc[fio2_mask & (df_chart['valuenum'] > 1.0), 'valuenum'] / 100.0

        return df_chart

    def extract_labevents(self, subject_ids):
        """Extracts arterial blood gas and metabolic lab values."""
        logger.info("Extracting labevents (blood gases)...")
        csv_path = self._csv_path(self.hosp_dir, "labevents")
        
        chunks = []
        for chunk in pd.read_csv(
            csv_path,
            usecols=['subject_id', 'hadm_id', 'charttime', 'itemid', 'valuenum'],
            chunksize=100000
        ):
            subset = chunk[chunk['itemid'].isin(LAB_ITEMS.keys()) & chunk['subject_id'].isin(subject_ids)]
            if len(subset) > 0:
                chunks.append(subset)

        if not chunks:
            return pd.DataFrame()

        df_lab = pd.concat(chunks, ignore_index=True)
        df_lab['charttime'] = pd.to_datetime(df_lab['charttime'])
        df_lab['item_name'] = df_lab['itemid'].map(LAB_ITEMS)
        return df_lab

    @staticmethod
    def _coalesce_columns(frame: pd.DataFrame, primary: str, secondary: str) -> pd.Series:
        """Coalesces two optional columns cleanly onto the frame index."""
        s1 = frame[primary] if primary in frame.columns else pd.Series(np.nan, index=frame.index, dtype=float)
        s2 = frame[secondary] if secondary in frame.columns else pd.Series(np.nan, index=frame.index, dtype=float)
        return s1.combine_first(s2).astype(float)

    def build_hourly_timeseries(
        self,
        cohort: pd.DataFrame,
        df_chart: pd.DataFrame,
        df_lab: pd.DataFrame,
        df_diag: pd.DataFrame,
        max_stay_hours: int = 168,
        ffill_limit: int = 6,
        bfill_limit: int = 0,
    ) -> pd.DataFrame:
        """
        Resamples patient vitals, ventilator parameters, and labs onto gapless hourly intervals.
        Enforces strict causal forward-fill boundaries (configurable backfill guard) and
        computes derived respiratory metrics (Driving Pressure, SF ratio, PF ratio, ROX Index).
        """
        logger.info("Resampling and constructing hourly aligned clinical timeseries...")

        records = []
        for _, stay in cohort.iterrows():
            stay_id = stay['stay_id']
            subject_id = stay['subject_id']
            hadm_id = stay['hadm_id']
            intime = pd.to_datetime(stay['intime'])
            outtime = pd.to_datetime(stay['outtime'])

            # Patient charts
            if df_chart is not None and len(df_chart) > 0:
                stay_chart = df_chart[df_chart['stay_id'] == stay_id].dropna(subset=['valuenum'])
            else:
                stay_chart = pd.DataFrame()

            if len(stay_chart) == 0:
                continue

            chart_pivot = stay_chart.pivot_table(
                index='charttime',
                columns='item_name',
                values='valuenum',
                aggfunc='mean'
            )

            # Labs for this patient during ICU window
            if df_lab is not None and len(df_lab) > 0:
                stay_labs = df_lab[
                    (df_lab['subject_id'] == subject_id) &
                    (df_lab['charttime'] >= intime - timedelta(hours=6)) &
                    (df_lab['charttime'] <= outtime + timedelta(hours=2))
                ].dropna(subset=['valuenum'])
            else:
                stay_labs = pd.DataFrame()

            if len(stay_labs) > 0:
                lab_pivot = stay_labs.pivot_table(
                    index='charttime',
                    columns='item_name',
                    values='valuenum',
                    aggfunc='mean'
                )
            else:
                lab_pivot = pd.DataFrame()

            # Combine chart and lab onto hourly bins (left-closed floor alignment)
            combined = pd.concat([chart_pivot, lab_pivot], axis=1)
            combined.index = pd.to_datetime(combined.index)
            hourly_obs = combined.resample('1h').mean()

            # Construct explicit continuous, gapless hourly grid for the ICU stay
            start_hr = intime.floor('h')
            end_hr = min(outtime.ceil('h'), start_hr + timedelta(hours=max_stay_hours))
            if end_hr < start_hr:
                continue

            continuous_grid = pd.date_range(start=start_hr, end=end_hr, freq='1h', name='timestamp')
            hourly = hourly_obs.reindex(continuous_grid)

            if len(hourly) < 3:  # require at least 3 hours of monitoring
                continue

            # Strictly causal forward fill; optional bounded backfill only if explicitly enabled
            if ffill_limit > 0:
                hourly = hourly.ffill(limit=ffill_limit)
            if bfill_limit > 0:
                hourly = hourly.bfill(limit=bfill_limit)

            # Consolidate duplicate/alternate physiological columns safely
            hourly['mean_arterial_pressure'] = self._coalesce_columns(hourly, 'map_art', 'map_nbp')
            hourly['peep'] = self._coalesce_columns(hourly, 'peep_set', 'peep_total')
            hourly['tidal_volume'] = self._coalesce_columns(hourly, 'tidal_volume_obs', 'tidal_volume_set')

            # Derived clinical metrics
            # 1. Driving Pressure = Plateau Pressure - PEEP
            if 'plateau_pressure' in hourly.columns and 'peep' in hourly.columns:
                hourly['driving_pressure'] = (hourly['plateau_pressure'] - hourly['peep']).clip(lower=0, upper=40)
            else:
                hourly['driving_pressure'] = np.nan

            # 2. SF Ratio = SpO2 / FiO2 (Non-invasive surrogate for PF ratio)
            if 'spo2' in hourly.columns and 'fio2' in hourly.columns:
                hourly['sf_ratio'] = hourly['spo2'] / (hourly['fio2'].clip(lower=0.21, upper=1.0))
            else:
                hourly['sf_ratio'] = np.nan

            # 3. PF Ratio = PaO2 / FiO2 (Standard Berlin definition of ARDS)
            if 'pao2' in hourly.columns and 'fio2' in hourly.columns:
                hourly['pf_ratio'] = hourly['pao2'] / (hourly['fio2'].clip(lower=0.21, upper=1.0))
            else:
                hourly['pf_ratio'] = np.nan

            # 4. ROX Index = (SpO2 / FiO2) / Respiratory Rate
            if 'sf_ratio' in hourly.columns and 'respiratory_rate' in hourly.columns:
                hourly['rox_index'] = (hourly['sf_ratio'] / hourly['respiratory_rate'].clip(lower=5)).clip(lower=1, upper=40)
            else:
                hourly['rox_index'] = np.nan

            # 5. Ventilatory Ratio / Normalized Tidal Volume by PBW
            pbw = float(stay['pbw_kg'])
            hourly['vt_per_kg_pbw'] = hourly['tidal_volume'] / pbw

            # Attach metadata
            hourly['stay_id'] = stay_id
            hourly['subject_id'] = subject_id
            hourly['hadm_id'] = hadm_id
            hourly['age'] = stay['anchor_age']
            hourly['gender'] = stay['gender']
            hourly['pbw_kg'] = pbw
            hourly['hour_from_intime'] = ((hourly.index - start_hr).total_seconds() / 3600).astype(int)

            records.append(hourly.reset_index())

        if not records:
            raise ValueError("No valid patient timeseries extracted.")

        full_ts = pd.concat(records, ignore_index=True)

        # Guarantee deterministic monotonic sort order per stay
        full_ts = full_ts.sort_values(['stay_id', 'hour_from_intime']).reset_index(drop=True)

        # Merge comorbidities
        comorb_cols = ['has_respiratory_failure', 'has_ards', 'has_pneumonia', 'has_copd', 'has_sepsis']
        if df_diag is not None and len(df_diag) > 0:
            full_ts = full_ts.merge(df_diag, on='hadm_id', how='left')
        for col in comorb_cols:
            if col not in full_ts.columns:
                full_ts[col] = 0
        full_ts[comorb_cols] = full_ts[comorb_cols].fillna(0).astype(int)

        logger.info(f"Successfully constructed hourly timeseries: {len(full_ts)} hourly records across {full_ts['stay_id'].nunique()} ICU stays.")
        return full_ts

    def label_respiratory_deterioration(self, df_ts: pd.DataFrame, lookahead_hours: int = 4) -> pd.DataFrame:
        """
        Defines clinically grounded Respiratory Deterioration event aligned with Berlin 2012 ARDS Definition:
        
        A patient hour t experiences an 'instant deterioration' if any of the following 5 clinical criteria trigger:
        1. Severe Hypoxemia:
           - PaO2/FiO2 <= 200 mmHg (Moderate-to-Severe ARDS cutoff per Berlin Definition)
           - OR SpO2/FiO2 < 180 (Non-invasive validated surrogate for P/F <= 150-200)
        2. Escalation Requirement:
           - FiO2 >= 0.70 with concurrent SpO2 < 90% (refractory hypoxemia despite high fraction)
        3. Ventilatory / Lung Injury Danger:
           - Driving pressure (Pplat - PEEP) > 18.0 cmH2O (excessive transpulmonary mechanical stress)
           - OR Acute Respiratory Acidosis (arterial pH < 7.25 and PaCO2 > 50.0 mmHg)
        4. Tachypneic Exhaustion / Impending Ventilatory Failure:
           - Respiratory Rate >= 32 breaths/min with ROX Index < 4.88 (validated intubation/failure threshold)

        Lookahead Target Construction:
        The forward predictive target for hour t is 1 if ANY instant deterioration occurs strictly in
        the forward window [t + 1, t + lookahead_hours], and 0 otherwise.
        Hour t itself is strictly excluded from its own forward label to prevent lookahead data leakage.
        """
        logger.info(f"Labeling respiratory deterioration events (lookahead={lookahead_hours}h)...")
        
        # 1. Clinical condition flags at current step
        hypoxemia = (df_ts['sf_ratio'] < 180.0) | (df_ts['pf_ratio'] <= 200.0)
        high_support = (df_ts['fio2'] >= 0.70) & (df_ts['spo2'] < 90.0)
        high_driving_p = df_ts['driving_pressure'] > 18.0
        resp_acidosis = (df_ts['ph'] < 7.25) & (df_ts['paco2'] > 50.0)
        resp_exhaustion = (df_ts['respiratory_rate'] >= 32.0) & (df_ts['rox_index'] < 4.88)

        # Store individual component flags for auditability
        df_ts['flag_hypoxemia'] = hypoxemia.fillna(False).astype(int)
        df_ts['flag_high_support'] = high_support.fillna(False).astype(int)
        df_ts['flag_high_driving_pressure'] = high_driving_p.fillna(False).astype(int)
        df_ts['flag_respiratory_acidosis'] = resp_acidosis.fillna(False).astype(int)
        df_ts['flag_respiratory_exhaustion'] = resp_exhaustion.fillna(False).astype(int)

        instant_deterioration = (
            hypoxemia | high_support | high_driving_p | resp_acidosis | resp_exhaustion
        ).fillna(False).astype(int)
        df_ts['instant_deterioration'] = instant_deterioration

        # 2. Lookahead target: max of instant deterioration in forward window [t+1, t+lookahead_hours]
        df_ts = df_ts.sort_values(['stay_id', 'hour_from_intime']).reset_index(drop=True)
        
        def compute_forward_target(s: pd.Series) -> pd.Series:
            # Reverse series so rolling window looks into future
            rev_events = s.iloc[::-1]
            # Shift by 1 step to exclude current time t (strictly t+1 to t+lookahead_hours)
            return rev_events.rolling(window=lookahead_hours, min_periods=1).max().shift(1).iloc[::-1]

        rolled = df_ts.groupby('stay_id')['instant_deterioration'].transform(compute_forward_target)
        df_ts['target_deterioration_lead'] = rolled.fillna(0).astype(int)
        df_ts['deterioration_next_4h'] = df_ts['target_deterioration_lead']
        df_labeled = df_ts
        
        pos_rate = df_labeled['target_deterioration_lead'].mean()
        logger.info(f"Deterioration labeling complete. Total hours: {len(df_labeled)}, Positive event rate: {pos_rate:.2%}")
        return df_labeled

    @staticmethod
    def audit_label_distribution(df_labeled: pd.DataFrame) -> dict:
        """
        Computes detailed statistical audit of deterioration labels and criteria breakdown.
        """
        total_rows = len(df_labeled)
        total_stays = df_labeled['stay_id'].nunique() if 'stay_id' in df_labeled.columns else 0
        total_patients = df_labeled['subject_id'].nunique() if 'subject_id' in df_labeled.columns else 0

        target_col = 'target_deterioration_lead' if 'target_deterioration_lead' in df_labeled.columns else 'deterioration_next_4h'
        pos_count = int(df_labeled[target_col].sum()) if target_col in df_labeled.columns else 0
        neg_count = total_rows - pos_count

        flags = {
            'hypoxemia': int(df_labeled['flag_hypoxemia'].sum()) if 'flag_hypoxemia' in df_labeled.columns else 0,
            'high_support': int(df_labeled['flag_high_support'].sum()) if 'flag_high_support' in df_labeled.columns else 0,
            'high_driving_pressure': int(df_labeled['flag_high_driving_pressure'].sum()) if 'flag_high_driving_pressure' in df_labeled.columns else 0,
            'respiratory_acidosis': int(df_labeled['flag_respiratory_acidosis'].sum()) if 'flag_respiratory_acidosis' in df_labeled.columns else 0,
            'respiratory_exhaustion': int(df_labeled['flag_respiratory_exhaustion'].sum()) if 'flag_respiratory_exhaustion' in df_labeled.columns else 0,
        }

        return {
            'total_rows': total_rows,
            'total_stays': total_stays,
            'total_patients': total_patients,
            'positive_count': pos_count,
            'negative_count': neg_count,
            'positive_prevalence': float(pos_count / total_rows) if total_rows > 0 else 0.0,
            'criteria_breakdown': flags,
        }

    def apply_quality_control_filters(
        self,
        cohort: pd.DataFrame,
        df_chart: pd.DataFrame = None,
        min_age: int = 18,
        min_los_hours: float = 4.0,
        min_hourly_intervals: int = 3,
        required_vitals: tuple = ("heart_rate", "spo2"),
    ) -> tuple:
        """
        Applies sequential patient exclusion and data quality control (QC) filters
        to the ICU cohort and returns (filtered_cohort, attrition_report).

        Sequential attrition stages:
        1. Adult inclusion gate: exclude anchor_age < min_age.
        2. Minimum ICU length-of-stay (LOS) gate: exclude (outtime - intime) < min_los_hours.
        3. Telemetry sufficiency gate (when df_chart is supplied):
           - Exclude stays with zero recorded observations for any parameter in required_vitals.
           - Exclude stays yielding fewer than min_hourly_intervals distinct hourly chart bins.
        """
        df_filtered = cohort.copy()
        df_filtered['intime'] = pd.to_datetime(df_filtered['intime'])
        df_filtered['outtime'] = pd.to_datetime(df_filtered['outtime'])

        initial_stays = int(df_filtered['stay_id'].nunique()) if len(df_filtered) > 0 else 0
        initial_patients = int(df_filtered['subject_id'].nunique()) if len(df_filtered) > 0 else 0

        # Stage 1: Exclude pediatric / non-adult admissions
        if 'anchor_age' in df_filtered.columns and len(df_filtered) > 0:
            adult_mask = df_filtered['anchor_age'].fillna(-1) >= min_age
            excluded_pediatric = int((~adult_mask).sum())
            df_filtered = df_filtered[adult_mask].copy()
        else:
            excluded_pediatric = 0

        # Stage 2: Exclude ultra-short ICU stays by LOS horizon
        if len(df_filtered) > 0 and min_los_hours > 0:
            los_hours = (df_filtered['outtime'] - df_filtered['intime']).dt.total_seconds() / 3600.0
            los_mask = los_hours >= min_los_hours
            excluded_short_los = int((~los_mask).sum())
            df_filtered = df_filtered[los_mask].copy()
        else:
            excluded_short_los = 0

        # Stage 3: Telemetry coverage & hourly monitoring span checks
        excluded_missing_telemetry = 0
        excluded_insufficient_hours = 0
        missing_telemetry_breakdown = {vital: 0 for vital in required_vitals}

        if df_chart is not None and len(df_filtered) > 0:
            valid_chart = df_chart.dropna(subset=['valuenum']) if len(df_chart) > 0 else df_chart
            if len(valid_chart) > 0:
                valid_chart = valid_chart.copy()
                valid_chart['chart_hour'] = pd.to_datetime(valid_chart['charttime']).dt.floor('h')

            surviving_stay_ids = set(df_filtered['stay_id'].tolist())

            # 3a. Required baseline telemetry presence
            stays_missing_any = set()
            for vital in required_vitals:
                if len(valid_chart) > 0:
                    stays_with_vital = set(
                        valid_chart.loc[valid_chart['item_name'] == vital, 'stay_id'].unique()
                    )
                else:
                    stays_with_vital = set()
                missing_for_vital = surviving_stay_ids - stays_with_vital
                missing_telemetry_breakdown[vital] = len(missing_for_vital)
                stays_missing_any.update(missing_for_vital)

            if stays_missing_any:
                excluded_missing_telemetry = len(stays_missing_any)
                df_filtered = df_filtered[~df_filtered['stay_id'].isin(stays_missing_any)].copy()

            # 3b. Minimum distinct hourly monitoring intervals in chartevents
            if len(df_filtered) > 0 and min_hourly_intervals > 0:
                surviving_after_vitals = set(df_filtered['stay_id'].tolist())
                if len(valid_chart) > 0:
                    hourly_counts = (
                        valid_chart[valid_chart['stay_id'].isin(surviving_after_vitals)]
                        .groupby('stay_id')['chart_hour']
                        .nunique()
                        .to_dict()
                    )
                else:
                    hourly_counts = {}

                insufficient_stays = {
                    sid for sid in surviving_after_vitals
                    if hourly_counts.get(sid, 0) < min_hourly_intervals
                }
                if insufficient_stays:
                    excluded_insufficient_hours = len(insufficient_stays)
                    df_filtered = df_filtered[~df_filtered['stay_id'].isin(insufficient_stays)].copy()

        final_stays = int(df_filtered['stay_id'].nunique()) if len(df_filtered) > 0 else 0
        final_patients = int(df_filtered['subject_id'].nunique()) if len(df_filtered) > 0 else 0
        total_excluded = initial_stays - final_stays

        attrition_report = {
            'initial_stays': initial_stays,
            'initial_patients': initial_patients,
            'excluded_pediatric_stays': excluded_pediatric,
            'excluded_short_los_stays': excluded_short_los,
            'excluded_missing_core_telemetry': excluded_missing_telemetry,
            'excluded_insufficient_hourly_intervals': excluded_insufficient_hours,
            'total_excluded_stays': total_excluded,
            'final_stays': final_stays,
            'final_patients': final_patients,
            'retention_rate': float(final_stays / initial_stays) if initial_stays > 0 else 0.0,
            'missing_telemetry_breakdown': missing_telemetry_breakdown,
        }

        self.last_attrition_report = attrition_report
        logger.info(
            "Cohort QC attrition: %d -> %d stays (%d patients); excluded pediatric=%d, "
            "short_los=%d, missing_telemetry=%d, short_hourly_span=%d.",
            initial_stays,
            final_stays,
            final_patients,
            excluded_pediatric,
            excluded_short_los,
            excluded_missing_telemetry,
            excluded_insufficient_hours,
        )
        return df_filtered.reset_index(drop=True), attrition_report

    def extract_qc_filtered_timeseries(
        self,
        cohort: pd.DataFrame = None,
        df_chart: pd.DataFrame = None,
        df_lab: pd.DataFrame = None,
        df_diag: pd.DataFrame = None,
        lookahead_hours: int = 4,
        min_age: int = 18,
        min_los_hours: float = 4.0,
        min_hourly_intervals: int = 3,
        required_vitals: tuple = ("heart_rate", "spo2"),
    ) -> tuple:
        """
        Executes end-to-end QC cohort filtering, hourly timeseries alignment via
        build_hourly_timeseries, and forward respiratory deterioration labeling.
        Returns (df_labeled, attrition_report).
        """
        if cohort is None:
            cohort = self.load_cohort()
        if df_diag is None:
            df_diag = self.load_comorbidities()
        if df_chart is None:
            df_chart = self.extract_chartevents(cohort['stay_id'].unique())
        if df_lab is None:
            df_lab = self.extract_labevents(cohort['subject_id'].unique())
        elif len(df_lab) == 0 and 'subject_id' not in df_lab.columns:
            df_lab = pd.DataFrame(columns=['subject_id', 'hadm_id', 'charttime', 'item_name', 'valuenum'])

        filtered_cohort, attrition_report = self.apply_quality_control_filters(
            cohort=cohort,
            df_chart=df_chart,
            min_age=min_age,
            min_los_hours=min_los_hours,
            min_hourly_intervals=min_hourly_intervals,
            required_vitals=required_vitals,
        )

        if len(filtered_cohort) == 0:
            raise ValueError("All ICU stays were excluded by quality control filters.")

        df_ts = self.build_hourly_timeseries(filtered_cohort, df_chart, df_lab, df_diag)

        # Enforce post-alignment hourly count QC guard
        stay_hour_counts = df_ts.groupby('stay_id')['hour_from_intime'].nunique()
        valid_aligned_stays = stay_hour_counts[stay_hour_counts >= min_hourly_intervals].index
        dropped_post_alignment = int(df_ts['stay_id'].nunique() - len(valid_aligned_stays))
        if dropped_post_alignment > 0:
            df_ts = df_ts[df_ts['stay_id'].isin(valid_aligned_stays)].copy()
            attrition_report['excluded_insufficient_hourly_intervals'] += dropped_post_alignment
            attrition_report['total_excluded_stays'] += dropped_post_alignment
            attrition_report['final_stays'] = int(df_ts['stay_id'].nunique())
            attrition_report['final_patients'] = int(df_ts['subject_id'].nunique())

        for col in ('ph', 'paco2', 'pao2', 'lactate'):
            if col not in df_ts.columns:
                df_ts[col] = np.nan

        df_labeled = self.label_respiratory_deterioration(df_ts, lookahead_hours=lookahead_hours)
        self.last_attrition_report = attrition_report
        return df_labeled, attrition_report
