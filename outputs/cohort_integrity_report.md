# MIMIC-IV Cohort Integrity & Referential Verification Report

**Raw Reference Directory**: `mimic-iv-demo-dataset\mimic-iv-clinical-database-demo-2.2`  
**Overall Status**: **PASS** (20/20 checks passed)

| Cohort File | Category | Integrity Check | Status | Details |
| :--- | :--- | :--- | :---: | :--- |
| `processed_mimic_cohort.csv` | Referential | subject_id in hosp/patients | **PASS** | 100 unique subjects; 0 orphaned |
| `processed_mimic_cohort.csv` | Referential | hadm_id in hosp/admissions | **PASS** | 128 unique hadm_ids; 0 orphaned |
| `processed_mimic_cohort.csv` | Referential | stay_id in icu/icustays | **PASS** | 139 unique stay_ids; 0 orphaned |
| `processed_mimic_cohort.csv` | Referential | hadm_id with diagnoses in hosp/diagnoses_icd | **PASS** | 128 hadm_ids w/ diagnoses; 0 missing in raw |
| `processed_mimic_cohort.csv` | Demographic | gender matches hosp/patients | **PASS** | 100/100 matched; 0 gender mismatches |
| `processed_mimic_cohort.csv` | Demographic | age matches hosp/patients anchor_age | **PASS** | 100/100 matched; 0 age mismatches |
| `processed_mimic_cohort.csv` | Temporal | Zero duplicate (stay_id, hour_from_intime) | **PASS** | 10,099 rows checked; 0 duplicate pairs |
| `processed_mimic_cohort.csv` | Temporal | Strictly monotonic hour_from_intime per stay | **PASS** | 139 stays checked; 0 non-monotonic stays |
| `processed_mimic_cohort.csv` | Targets | Valid binary deterioration labels (0/1) | **PASS** | 0 invalid/NaN target entries |
| `processed_mimic_cohort.csv` | Schema | src/data/schemas.py validate_cohort_dataframe | **PASS** | 0 errors; 9 bound warnings |
| `respiratory_cohort.csv` | Referential | subject_id in hosp/patients | **PASS** | 52 unique subjects; 0 orphaned |
| `respiratory_cohort.csv` | Referential | hadm_id in hosp/admissions | **PASS** | 77 unique hadm_ids; 0 orphaned |
| `respiratory_cohort.csv` | Referential | stay_id in icu/icustays | **PASS** | 87 unique stay_ids; 0 orphaned |
| `respiratory_cohort.csv` | Referential | hadm_id with diagnoses in hosp/diagnoses_icd | **PASS** | 77 hadm_ids w/ diagnoses; 0 missing in raw |
| `respiratory_cohort.csv` | Demographic | gender matches hosp/patients | **PASS** | 52/52 matched; 0 gender mismatches |
| `respiratory_cohort.csv` | Demographic | age matches hosp/patients anchor_age | **PASS** | 52/52 matched; 0 age mismatches |
| `respiratory_cohort.csv` | Temporal | Zero duplicate (stay_id, hour_from_intime) | **PASS** | 7,324 rows checked; 0 duplicate pairs |
| `respiratory_cohort.csv` | Temporal | Strictly monotonic hour_from_intime per stay | **PASS** | 87 stays checked; 0 non-monotonic stays |
| `respiratory_cohort.csv` | Targets | Valid binary deterioration labels (0/1) | **PASS** | 0 invalid/NaN target entries |
| `respiratory_cohort.csv` | Schema | src/data/schemas.py validate_cohort_dataframe | **PASS** | 0 errors; 8 bound warnings |
