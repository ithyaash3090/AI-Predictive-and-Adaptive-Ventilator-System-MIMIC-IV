# Clinical Data Dictionary

Comprehensive technical and clinical reference for every raw, engineered, demographic, comorbidity, and target variable present in `outputs/processed_mimic_cohort.csv` (41 columns across 10,099 hourly observations and 139 ICU stays) and `outputs/respiratory_cohort.csv` (43 columns across 7,324 hourly observations).

All physiological plausibility bounds align strictly with `PHYSIOLOGICAL_BOUNDS` and `HourlyTelemetryRecord` in `src/data/schemas.py`, and extraction/labeling definitions align with `MimicIvExtractor` in `src/data/extractor.py`.

---

## 1. Identifiers & Temporal Coordinates

| Column Name | Data Type | Clinical Unit | MIMIC-IV Source Table / ItemID(s) | Physiological Plausibility Bounds | Clinical Definition |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `timestamp` | `datetime64 / object` | ISO-8601 Timestamp | Derived from `icu/icustays.intime` (`1h` grid) | Within `[intime.floor('h'), outtime.ceil('h')]` | Hourly aligned UTC/shifted clinical timestamp representing the start of the 1-hour observation window. |
| `stay_id` | `int64` | Identifier | `icu/icustays.stay_id` | Positive integer | Unique ICU admission encounter identifier used as the primary grouping key for hourly resampling and causal forward-fill boundaries. |
| `subject_id` | `int64` | Identifier | `hosp/patients.subject_id` | Positive integer | Unique patient identifier used for patient-level `GroupKFold` cross-validation splitting to prevent cross-admission data leakage. |
| `hadm_id` | `int64` | Identifier | `hosp/admissions.hadm_id` | Positive integer | Unique hospital admission encounter identifier used to join ICD-9/ICD-10 comorbidity diagnoses. |
| `hour_from_intime` | `int64` | Hours (`h`) | Derived (`(timestamp - start_hr) / 3600`) | `>= 0` (capped at `max_stay_hours = 168`) | Elapsed hours since ICU admission floor timestamp; monotonically increasing integer coordinate within each `stay_id`. |

---

## 2. Vital Signs & Hemodynamics

| Column Name | Data Type | Clinical Unit | MIMIC-IV Source Table / ItemID(s) | Physiological Plausibility Bounds | Clinical Definition |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `heart_rate` | `float64` | `bpm` | `icu/chartevents` (`itemid: 220045`) | `20.0 - 250.0 bpm` | Hourly mean heart rate (beats per minute); primary hemodynamic indicator of sympathetic stress, tachycardia, or shock. |
| `respiratory_rate` | `float64` | `breaths/min` | `icu/chartevents` (`itemid: 220210`) | `4.0 - 60.0 breaths/min` | Hourly mean total respiratory rate (spontaneous + ventilator-delivered breaths per minute). |
| `spo2` | `float64` | `%` | `icu/chartevents` (`itemid: 220277`) | `50.0 - 100.0 %` | Hourly mean peripheral capillary oxygen saturation measured by pulse oximetry. |
| `map_art` | `float64` | `mmHg` | `icu/chartevents` (`itemid: 220052`) | `20.0 - 200.0 mmHg` | Hourly mean invasive arterial line mean arterial pressure (Arterial Blood Pressure mean). |
| `map_nbp` | `float64` | `mmHg` | `icu/chartevents` (`itemid: 220181`) | `20.0 - 200.0 mmHg` | Hourly mean non-invasive cuff mean arterial pressure (Non Invasive Blood Pressure mean). |
| `mean_arterial_pressure` | `float64` | `mmHg` | Coalesced (`map_art` primary, `map_nbp` fallback) | `20.0 - 200.0 mmHg` | Unified hourly mean arterial pressure prioritizing invasive arterial line readings (`map_art`) over cuff readings (`map_nbp`). |

---

## 3. Ventilator Settings & Lung Mechanics

| Column Name | Data Type | Clinical Unit | MIMIC-IV Source Table / ItemID(s) | Physiological Plausibility Bounds | Clinical Definition |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `fio2` | `float64` | `fraction (0.21-1.0)` | `icu/chartevents` (`itemid: 223835`) | `0.21 - 1.00` | Fraction of inspired oxygen delivered by the ventilator or oxygen interface; values recorded as percentages (`21-100`) are normalized to fractions (`0.21-1.0`). |
| `peep_set` | `float64` | `cmH2O` | `icu/chartevents` (`itemid: 220339`) | `0.0 - 35.0 cmH2O` | Clinician-ordered Positive End-Expiratory Pressure setting on the mechanical ventilator. |
| `peep_total` | `float64` | `cmH2O` | `icu/chartevents` (`itemid: 224700`) | `0.0 - 35.0 cmH2O` | Measured total Positive End-Expiratory Pressure (applied PEEP plus intrinsic/auto-PEEP). |
| `peep` | `float64` | `cmH2O` | Coalesced (`peep_set` primary, `peep_total` fallback) | `0.0 - 35.0 cmH2O` | Unified Positive End-Expiratory Pressure used for alveolar recruitment assessment and driving pressure calculation. |
| `tidal_volume_obs` | `float64` | `mL` | `icu/chartevents` (`itemid: 224685`) | `50.0 - 1500.0 mL` | Measured expired tidal volume per breath delivered/exhaled by the patient. |
| `tidal_volume_set` | `float64` | `mL` | `icu/chartevents` (`itemid: 224684`) | `50.0 - 1500.0 mL` | Clinician-prescribed target tidal volume in volume-controlled ventilation modes. |
| `tidal_volume` | `float64` | `mL` | Coalesced (`tidal_volume_obs` primary, `tidal_volume_set` fallback) | `50.0 - 1500.0 mL` | Unified hourly tidal volume prioritizing observed exhaled volume (`tidal_volume_obs`) with fallback to set volume (`tidal_volume_set`). |
| `plateau_pressure` | `float64` | `cmH2O` | `icu/chartevents` (`itemid: 224696`) | `5.0 - 60.0 cmH2O` | End-inspiratory alveolar pressure during an inspiratory hold maneuver; ARDSNet lung-protective ceiling is `<= 30.0 cmH2O`. |
| `peak_insp_pressure` | `float64` | `cmH2O` | `icu/chartevents` (`itemid: 224695`) | `5.0 - 70.0 cmH2O` | Maximum airway pressure reached during inspiration, reflecting both airway resistance and alveolar compliance. |
| `minute_volume` | `float64` | `L/min` | `icu/chartevents` (`itemid: 224687`) | `1.0 - 40.0 L/min` | Total volume of gas inhaled/exhaled per minute (`tidal_volume * respiratory_rate`). |

---

## 4. Arterial Blood Gas Laboratories

| Column Name | Data Type | Clinical Unit | MIMIC-IV Source Table / ItemID(s) | Physiological Plausibility Bounds | Clinical Definition |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `pao2` | `float64` | `mmHg` | `hosp/labevents` (`itemid: 50821`) | `20.0 - 600.0 mmHg` | Arterial partial pressure of oxygen measured from arterial blood gas (ABG) analysis. |
| `paco2` | `float64` | `mmHg` | `hosp/labevents` (`itemid: 50818`) | `10.0 - 150.0 mmHg` | Arterial partial pressure of carbon dioxide; elevated levels (`> 50.0 mmHg`) with acidemia indicate hypercapnic ventilatory failure. |
| `ph` | `float64` | `pH units` | `hosp/labevents` (`itemid: 50820`) | `6.80 - 7.80` | Arterial blood acidity/alkalinity; `pH < 7.25` paired with `PaCO2 > 50.0 mmHg` defines acute respiratory acidosis. |
| `lactate` | `float64` | `mmol/L` | `hosp/labevents` (`itemid: 50813`) | `0.1 - 30.0 mmol/L` | Blood lactate concentration serving as a biomarker of tissue hypoperfusion, anaerobic metabolism, or septic shock. |

---

## 5. Derived Physiological Indices

| Column Name | Data Type | Clinical Unit | MIMIC-IV Source Table / ItemID(s) | Physiological Plausibility Bounds | Clinical Definition |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `driving_pressure` | `float64` | `cmH2O` | Derived (`plateau_pressure - peep`, clipped `[0, 40]`) | `-5.0 - 50.0 cmH2O` | Cyclic transpulmonary parenchymal strain (`Pplat - PEEP`); values `> 18.0 cmH2O` indicate excessive barotrauma/volutrauma risk. |
| `sf_ratio` | `float64` | `ratio` (`% / fraction`) | Derived (`spo2 / fio2.clip(0.21, 1.0)`) | `50.0 - 476.19` | Non-invasive oxygenation index (`SpO2 / FiO2`); values `< 180` serve as a validated surrogate for moderate-to-severe hypoxemia (`P/F <= 200`). |
| `pf_ratio` | `float64` | `mmHg` | Derived (`pao2 / fio2.clip(0.21, 1.0)`) | `20.0 - 700.0 mmHg` | Berlin 2012 ARDS oxygenation index (`PaO2 / FiO2`): Mild (`200-300`), Moderate (`100-200`), Severe (`<= 100 mmHg`). |
| `rox_index` | `float64` | `index` | Derived (`(sf_ratio / respiratory_rate.clip(lower=5)).clip(1, 40)`) | `0.5 - 60.0` | Ratio of Oxygenation (`(SpO2 / FiO2) / RR`); values `< 4.88` combined with tachypnea indicate high risk of ventilatory failure. |
| `vt_per_kg_pbw` | `float64` | `mL/kg PBW` | Derived (`tidal_volume / pbw_kg`) | `2.0 - 20.0 mL/kg PBW` | Tidal volume normalized to Predicted Body Weight; ARDSNet lung-protective target envelope is `4.0 - 8.0 mL/kg PBW`. |

---

## 6. Patient Demographics, Comorbidity Flags & Cohort Labels

| Column Name | Data Type | Clinical Unit | MIMIC-IV Source Table / ItemID(s) | Physiological Plausibility Bounds | Clinical Definition |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `age` | `int64` | `years` | `hosp/patients.anchor_age` | `18.0 - 120.0 years` | Patient age at anchor year; MIMIC-IV shifts patients older than 89 to `91` for de-identification. |
| `gender` | `object` | Category (`M`/`F`) | `hosp/patients.gender` | `{"M", "F"}` | Biological sex recorded in hospital administrative records, used to estimate Predicted Body Weight (`pbw_kg`). |
| `pbw_kg` | `float64` | `kg` | Derived from `gender` (`M: 70.0`, `F: 56.0`) | `25.0 - 150.0 kg` | Estimated Predicted Body Weight used to normalize tidal volume (`vt_per_kg_pbw`) for lung-protective ventilation. |
| `has_respiratory_failure` | `int64` | Binary (`0`/`1`) | `hosp/diagnoses_icd` + `hosp/d_icd_diagnoses` | `{0, 1}` | Flag indicating ICD diagnosis matching respiratory failure for the hospital admission (`hadm_id`). |
| `has_ards` | `int64` | Binary (`0`/`1`) | `hosp/diagnoses_icd` + `hosp/d_icd_diagnoses` | `{0, 1}` | Flag indicating ICD diagnosis matching ARDS / acute respiratory distress for the hospital admission (`hadm_id`). |
| `has_pneumonia` | `int64` | Binary (`0`/`1`) | `hosp/diagnoses_icd` + `hosp/d_icd_diagnoses` | `{0, 1}` | Flag indicating ICD diagnosis matching pneumonia for the hospital admission (`hadm_id`). |
| `has_copd` | `int64` | Binary (`0`/`1`) | `hosp/diagnoses_icd` + `hosp/d_icd_diagnoses` | `{0, 1}` | Flag indicating ICD diagnosis matching chronic obstructive pulmonary disease (`COPD`) or emphysema. |
| `has_sepsis` | `int64` | Binary (`0`/`1`) | `hosp/diagnoses_icd` + `hosp/d_icd_diagnoses` | `{0, 1}` | Flag indicating ICD diagnosis matching sepsis or septic shock for the hospital admission (`hadm_id`). |
| `total_diagnoses` | `int64` | `count` | `hosp/diagnoses_icd` (grouped by `hadm_id`) | `>= 0` | Total number of ICD-9/ICD-10 diagnosis codes recorded during the hospital admission, reflecting baseline comorbidity burden. |
| `primary_respiratory_etiology` | `object` | Category | `scripts/extract_respiratory_cohort.py` (`hosp/d_icd_diagnoses`) | Categorical string | Present in `outputs/respiratory_cohort.csv`; highest-priority respiratory pathology category assigned per admission (`Acute Respiratory Failure`, `ARDS`, `Severe Pneumonia`, `COPD Exacerbation`, `Acute Hypoxemic Distress`, `Asthma / Bronchospasm`, `Secondary Pulmonary Compromise`). |
| `is_respiratory_cohort` | `int64` | Binary (`0`/`1`) | `scripts/extract_respiratory_cohort.py` | `{0, 1}` | Present in `outputs/respiratory_cohort.csv`; indicator (`1`) confirming the patient belongs to the respiratory-pathology subcohort. |

---

## 7. Deterioration Target Labels & Component Flags

### Primary Target Labels (Present in Cohort CSVs)

| Column Name | Data Type | Clinical Unit | MIMIC-IV Source Table / ItemID(s) | Physiological Plausibility Bounds | Clinical Definition |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `instant_deterioration` | `int64` | Binary (`0`/`1`) | Derived in `src/data/extractor.py` (`label_respiratory_deterioration`) | `{0, 1}` | Equals `1` at hour `t` if any of the 5 clinical deterioration criteria trigger at hour `t`: (1) `sf_ratio < 180` or `pf_ratio <= 200`, (2) `fio2 >= 0.70` and `spo2 < 90`, (3) `driving_pressure > 18.0`, (4) `ph < 7.25` and `paco2 > 50.0`, or (5) `respiratory_rate >= 32.0` and `rox_index < 4.88`. |
| `target_deterioration_lead` | `int64` | Binary (`0`/`1`) | Derived in `src/data/extractor.py` (4-hour forward rolling max) | `{0, 1}` | Supervised prediction target at hour `t`: equals `1` if `instant_deterioration == 1` occurs strictly within the future window `[t + 1, t + 4]` hours for the same `stay_id`, excluding hour `t` itself to prevent lookahead data leakage. |

### Component Audit Flags (Generated by `MimicIvExtractor.label_respiratory_deterioration`)

| Column Name | Data Type | Clinical Unit | MIMIC-IV Source Table / ItemID(s) | Physiological Plausibility Bounds | Clinical Definition |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `flag_hypoxemia` | `int64` | Binary (`0`/`1`) | Derived (`sf_ratio < 180.0` or `pf_ratio <= 200.0`) | `{0, 1}` | Component trigger indicating moderate-to-severe hypoxemia aligned with Berlin ARDS thresholds. |
| `flag_high_support` | `int64` | Binary (`0`/`1`) | Derived (`fio2 >= 0.70` and `spo2 < 90.0`) | `{0, 1}` | Component trigger indicating refractory hypoxemia despite high supplemental oxygen fraction. |
| `flag_high_driving_pressure` | `int64` | Binary (`0`/`1`) | Derived (`driving_pressure > 18.0`) | `{0, 1}` | Component trigger indicating excessive mechanical lung stress and barotrauma risk. |
| `flag_respiratory_acidosis` | `int64` | Binary (`0`/`1`) | Derived (`ph < 7.25` and `paco2 > 50.0`) | `{0, 1}` | Component trigger indicating acute uncompensated hypercapnic respiratory acidosis. |
| `flag_respiratory_exhaustion` | `int64` | Binary (`0`/`1`) | Derived (`respiratory_rate >= 32.0` and `rox_index < 4.88`) | `{0, 1}` | Component trigger indicating tachypneic respiratory muscle fatigue and impending ventilatory failure. |
