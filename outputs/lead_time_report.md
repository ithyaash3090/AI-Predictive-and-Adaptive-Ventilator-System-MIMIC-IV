# Early Warning Lead-Time Distribution Report

- **Rows Evaluated**: 7,324
- **Patients (GroupKFold)**: 52
- **Total Stays**: 87
- **Deteriorating Stays**: 41
- **Alert Probability Threshold**: 0.50

## Model Lead-Time Summary (Hours Before Deterioration Onset)

| Model | TP Stays | Mean (h) | Median (h) | IQR (h) | Min (h) | Max (h) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression (L2) | 6 | 2.67 | 3.00 | 0.75 | 1.00 | 4.00 |
| Random Forest | 1 | 3.00 | 3.00 | 0.00 | 3.00 | 3.00 |
| LightGBM | 3 | 2.67 | 3.00 | 0.50 | 2.00 | 3.00 |
| XGBoost | 4 | 2.25 | 2.50 | 1.25 | 1.00 | 3.00 |
