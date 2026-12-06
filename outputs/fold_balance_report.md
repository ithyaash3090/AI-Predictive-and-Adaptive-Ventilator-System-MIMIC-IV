# MIMIC-IV 5-Fold PatientGroupKFold Class Balance Audit Report

**Source Dataset**: `outputs\respiratory_cohort.csv`  
**Target Column**: `target_deterioration_lead`  
**Overall Cohort**: 7,324 rows, 52 patients, 87 ICU stays, 1,154 positive hours (15.76%)  
**Zero-Positive Folds**: 0  
**Extreme Skew Folds**: 0  
**Patient Leakage Detected**: No  
**Overall Audit Status**: **PASS**

## Per-Fold Validation Distribution

| Fold | Patients | ICU Stays | Hourly Rows | Positives | Prevalence | Diff vs Overall (pp) | Status |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Fold 1 | 11 | 18 | 1,473 | 173 | 11.74% | -4.01 | PASS |
| Fold 2 | 10 | 19 | 1,457 | 206 | 14.14% | -1.62 | PASS |
| Fold 3 | 10 | 17 | 1,457 | 259 | 17.78% | +2.02 | PASS |
| Fold 4 | 11 | 19 | 1,480 | 171 | 11.55% | -4.20 | PASS |
| Fold 5 | 10 | 14 | 1,457 | 345 | 23.68% | +7.92 | PASS |
| **Total** | **52** | **87** | **7,324** | **1,154** | **15.76%** | **+0.00** | **PASS** |
