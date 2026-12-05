# Phase 1 End-to-End Respiratory Screening, Failure Prediction & Ventilator Report

> **Feature Isolation Policy**: Strictly zero ICD diagnosis elaboration columns or target leaks (`has_*`, `primary_respiratory_etiology`, `instant_deterioration`) entered model feature matrices (`28` raw/derived physiological + ventilator parameters only).

## 1. Stage 1: Stay-Level Respiratory Disease Screening (vs Held-Out MIMIC-IV ICD Labels)

| Model | Fold Accuracy | Fold AUROC | Fold F1 |
| :--- | :--- | :--- | :--- |
| Logistic Regression | 64.81% | 0.7224 | 0.6467 |
| Random Forest | 69.13% | 0.7395 | 0.7016 |
| LightGBM | 68.36% | 0.7145 | 0.7000 |
| XGBoost | 72.72% | 0.7521 | 0.7352 |

- **Multi-Class Subtype Group OOF Accuracy**: `61.87%` (Balanced Accuracy: `35.81%`)
- **Acute Resp Failure / ARDS Detection F1 (Pure Physiology)**: `0.7470` (Recall: `0.8378`)

## 2. Stage 2: Acute Respiratory Failure / Deterioration Prediction Accuracy

### A. Respiratory-Oriented Cohort (`7,324` hourly rows, `87` stays, `52` patients)

| Model | Accuracy (+/- Std) | AUROC | AUPRC | Sensitivity | Specificity | F1 | Brier |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Logistic Regression | 91.34% (+/- 2.24%) | 0.9176 | 0.7802 | 0.6111 | 0.9689 | 0.6867 | 0.0657 |
| Random Forest | 94.41% (+/- 2.10%) | 0.9389 | 0.8478 | 0.7189 | 0.9862 | 0.8011 | 0.0515 |
| LightGBM | 94.02% (+/- 2.18%) | 0.9264 | 0.8301 | 0.6993 | 0.9837 | 0.7813 | 0.0514 |
| XGBoost | 93.95% (+/- 2.30%) | 0.9284 | 0.8299 | 0.6843 | 0.9862 | 0.7756 | 0.0512 |

### B. General ICU Cohort (`10,099` hourly rows, `139` stays, `100` patients)

| Model | Accuracy (+/- Std) | AUROC | AUPRC | Sensitivity | Specificity | F1 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Logistic Regression | 92.52% (+/- 1.35%) | 0.9235 | 0.7642 | 0.6079 | 0.9752 | 0.6843 |
| Random Forest | 95.13% (+/- 1.10%) | 0.9461 | 0.8392 | 0.7118 | 0.9880 | 0.7951 |
| LightGBM | 95.07% (+/- 1.19%) | 0.9393 | 0.8320 | 0.7231 | 0.9855 | 0.7958 |
| XGBoost | 95.13% (+/- 1.32%) | 0.9416 | 0.8348 | 0.7256 | 0.9853 | 0.7977 |

## 3. Stage 3: Adaptive Ventilator Closed-Loop Control Integration

| Scenario | Stay ID | Hour | Predicted Risk | Urgency | Current -> Proposed (FiO2 / PEEP / Vt) | All Safety Passed |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| High-Risk Respiratory Failure State | 30932571 | 18h | 97.9% | `CRITICAL` | `0.60 / 8.0 / 420mL` -> `0.60 / 8.0 / 420mL` | `True` |
| Stable Baseline State | 30057454 | 0h | 4.5% | `LOW` | `0.40 / 8.0 / 420mL` -> `0.35 / 7.0 / 420mL` | `True` |
