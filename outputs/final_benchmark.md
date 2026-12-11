# Final Multi-Model Clinical Benchmark Report

## Experimental Protocol & Cohort Scope

- **Evaluation Scheme**: 5-Fold Patient-Level GroupKFold (zero patient or stay leakage)
- **Cohort Size**: 7,324 hourly observations across 52 patients (87 ICU stays)
- **Positive Deterioration Rate**: 1,154 / 7,324 (15.76%)
- **Feature Set**: 28 physiological and temporal features (zero ICD/diagnosis leakage)
- **Calibration Target**: Specificity >= 0.95 for ICU false-alarm suppression

## Table 1: Overall Discrimination, Classification (Threshold = 0.50), and Calibration

| Model | AUROC (Mean +/- Std) | AUPRC (Mean +/- Std) | Sensitivity | Specificity | Precision | F1 | Brier |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (L2) | 0.8700 +/- 0.0432 | 0.7439 +/- 0.0832 | 0.7522 | 0.9053 | 0.5978 | 0.6662 | 0.1076 |
| Random Forest | 0.9335 +/- 0.0290 | 0.8395 +/- 0.0196 | 0.7236 | 0.9763 | 0.8512 | 0.7822 | 0.0598 |
| LightGBM | 0.9315 +/- 0.0204 | 0.8439 +/- 0.0219 | 0.7868 | 0.9609 | 0.7903 | 0.7885 | 0.0558 |
| XGBoost | 0.9287 +/- 0.0241 | 0.8395 +/- 0.0215 | 0.7764 | 0.9605 | 0.7860 | 0.7812 | 0.0568 |

## Table 2: Calibrated Operating Point Metrics (Target Specificity >= 0.95)

| Model | Calibrated Threshold | Cal. Sensitivity | Cal. Specificity | Cal. Precision | Cal. F1 | TP / FP / TN / FN |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (L2) | 0.6984 | 0.6759 | 0.9501 | 0.7169 | 0.6958 | 780 / 308 / 5862 / 374 |
| Random Forest | 0.4016 | 0.8059 | 0.9501 | 0.7512 | 0.7776 | 930 / 308 / 5862 / 224 |
| LightGBM | 0.4170 | 0.7990 | 0.9502 | 0.7502 | 0.7738 | 922 / 307 / 5863 / 232 |
| XGBoost | 0.4410 | 0.7877 | 0.9501 | 0.7469 | 0.7668 | 909 / 308 / 5862 / 245 |
