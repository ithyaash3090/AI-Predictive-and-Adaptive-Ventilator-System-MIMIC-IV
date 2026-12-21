# Section 4: Experimental Results & Performance Comparison Matrix

Publication-ready Markdown tables summarizing cohort demographics, 5-fold patient-level GroupKFold cross-validation benchmarks, early warning lead-time distributions, and closed-loop 24-hour acute lung injury simulation outcomes. All metrics are reported in strict zero-emoji format aligned with `outputs/final_benchmark.md`, `outputs/lead_time_report.md`, `outputs/demographic_summary.md`, and `outputs/simulation_results.json`.

---

## Table 4.1: Cohort Demographics & Modeling Scope

| Cohort Partition | Metric | Value | Notes |
| --- | --- | :---: | --- |
| MIMIC-IV Demo Population | Unique Patients (`subject_id`) | 100 | `hosp/patients.csv.gz` |
| MIMIC-IV Demo Population | Inpatient Admissions (`hadm_id`) | 275 | `hosp/admissions.csv.gz` |
| MIMIC-IV Demo Population | Anchor Age (Mean +/- Std, Years) | 61.75 +/- 16.17 | Median 63.00 (IQR 20.25) |
| MIMIC-IV Demo Population | Sex Distribution (M / F) | 57 (57.00%) / 43 (43.00%) | Full demo cohort |
| Respiratory ICU Cohort | Unique Patients (`subject_id`) | 52 | 5-fold GroupKFold grouping key |
| Respiratory ICU Cohort | ICU Stays (`stay_id`) | 87 | 41 deteriorating stays |
| Respiratory ICU Cohort | Hourly Observations | 7,324 | 28 zero-leakage features |
| Respiratory ICU Cohort | Positive Deterioration Rate | 1,154 / 7,324 (15.76%) | 4h pre-onset lead window |
| Respiratory ICU Cohort | Age (Mean +/- Std, Years) | 61.87 +/- 15.77 | Across 52 respiratory patients |
| Respiratory ICU Cohort | Sex Distribution (M / F) | 27 (51.92%) / 25 (48.08%) | Across 52 respiratory patients |

---

## Table 4.2: 5-Fold GroupKFold Model Performance Comparison (Threshold = 0.50)

| Model | AUROC (Mean +/- Std) | AUPRC (Mean +/- Std) | Sensitivity | Specificity | Precision | F1 | Brier Score |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (L2) | 0.8700 +/- 0.0432 | 0.7439 +/- 0.0832 | 0.7522 | 0.9053 | 0.5978 | 0.6662 | 0.1076 |
| Random Forest | 0.9335 +/- 0.0290 | 0.8395 +/- 0.0196 | 0.7236 | 0.9763 | 0.8512 | 0.7822 | 0.0598 |
| LightGBM | 0.9315 +/- 0.0204 | 0.8439 +/- 0.0219 | 0.7868 | 0.9609 | 0.7903 | 0.7885 | 0.0558 |
| XGBoost | 0.9287 +/- 0.0241 | 0.8395 +/- 0.0215 | 0.7764 | 0.9605 | 0.7860 | 0.7812 | 0.0568 |

---

## Table 4.3: Calibrated Operating Point Metrics (Target Specificity >= 0.95)

| Model | Calibrated Threshold | Cal. Sensitivity | Cal. Specificity | Cal. Precision | Cal. F1 | Confusion Matrix (TP / FP / TN / FN) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (L2) | 0.6984 | 0.6759 | 0.9501 | 0.7169 | 0.6958 | 780 / 308 / 5862 / 374 |
| Random Forest | 0.4016 | 0.8059 | 0.9501 | 0.7512 | 0.7776 | 930 / 308 / 5862 / 224 |
| LightGBM | 0.4170 | 0.7990 | 0.9502 | 0.7502 | 0.7738 | 922 / 307 / 5863 / 232 |
| XGBoost | 0.4410 | 0.7877 | 0.9501 | 0.7469 | 0.7668 | 909 / 308 / 5862 / 245 |

---

## Table 4.4: Early Warning Lead-Time Distribution (True-Positive Stays Before Onset)

Evaluated strictly on true-positive alerts occurring prior to clinical deterioration onset at probability threshold 0.50 across 87 ICU stays (41 deteriorating stays).

| Model | TP Stays | Mean Lead Time (h) | Median (h) | IQR (h) | Min (h) | Max (h) |
| --- | ---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (L2) | 6 | 2.67 | 3.00 | 0.75 | 1.00 | 4.00 |
| Random Forest | 1 | 3.00 | 3.00 | 0.00 | 3.00 | 3.00 |
| LightGBM | 3 | 2.67 | 3.00 | 0.50 | 2.00 | 3.00 |
| XGBoost | 4 | 2.25 | 2.50 | 1.25 | 1.00 | 3.00 |

---

## Table 4.5: Closed-Loop 24-Hour Acute Lung Injury Simulation Outcomes

Comparison of Fixed Standard Ventilator Management vs AI-Powered Adaptive Strategy (`outputs/simulation_results.json`, `scenario = acute_lung_injury`, `total_steps = 24`).

| Clinical Outcome Metric | Fixed Settings | AI Adaptive Strategy | Improvement / Delta |
| --- | :---: | :---: | :---: |
| Minimum SpO2 (%) | 87.9 | 89.2 | +1.3% |
| Mean SpO2 (%) | 93.8 | 94.6 | +0.8% |
| Maximum Driving Pressure (cmH2O) | 19.6 | 15.7 | -3.9 cmH2O |
| Mean Driving Pressure (cmH2O) | 13.0 | 10.8 | -2.2 cmH2O |
| Maximum Plateau Pressure (cmH2O) | 24.6 | 23.5 | -1.1 cmH2O |
| Hours in Hypoxemia (SpO2 < 88%) | 1 | 0 | -1 hour (100% reduction) |
| Hours in High Driving Pressure (DeltaP > 14 cmH2O) | 8 | 4 | -4 hours (50% reduction) |
