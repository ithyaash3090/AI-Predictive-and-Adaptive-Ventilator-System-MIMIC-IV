# MIMIC-IV Missing Value Imputation Benchmark Report

**Source Dataset**: `outputs\processed_mimic_cohort.csv`  
**Holdout Masking**: 15.0% deterministic random mask (7,333 masked observations, seed=42)  
**Temporal Forward-Fill Strategy**: Capped at 6 hours per ICU stay, fallback to stay median (then global median)

## 1. Per-Parameter Reconstruction Error Comparison (MAE & RMSE)

| Parameter | Unit | Masked N | Mean MAE | Median MAE | FFill MAE | Mean RMSE | Median RMSE | FFill RMSE | Best (MAE) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| SpO2 | % | 1,510 | 2.1176 | 2.0789 | 1.4536 | 2.7516 | 2.7671 | 2.4086 | Bounded FFill (limit=6h) |
| Heart Rate | bpm | 1,511 | 14.8886 | 14.8764 | 6.3116 | 18.4920 | 18.4987 | 9.7625 | Bounded FFill (limit=6h) |
| Respiratory Rate | insp/min | 1,511 | 4.1582 | 4.1895 | 3.3176 | 5.4997 | 5.5851 | 4.9202 | Bounded FFill (limit=6h) |
| MAP | mmHg | 1,472 | 10.6925 | 10.5469 | 8.1454 | 14.8247 | 14.8764 | 12.7889 | Bounded FFill (limit=6h) |
| FiO2 | fraction | 727 | 0.1164 | 0.1016 | 0.0165 | 0.1641 | 0.1780 | 0.0784 | Bounded FFill (limit=6h) |
| PEEP | cmH2O | 602 | 2.2816 | 1.7622 | 0.1802 | 2.9127 | 3.2706 | 0.8848 | Bounded FFill (limit=6h) |

## 2. Overall Average Error Across All Benchmarked Parameters

| Imputation Strategy | Macro-Average MAE | Macro-Average RMSE |
| :--- | ---: | ---: |
| Global Mean Imputation | 5.7092 | 7.4408 |
| Global Median Imputation | 5.5926 | 7.5293 |
| Bounded Temporal Forward-Fill (limit=6h + stay median) | 3.2375 | 5.1406 |
