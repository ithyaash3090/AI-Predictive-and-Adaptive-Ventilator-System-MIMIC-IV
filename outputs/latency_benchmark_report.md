# MIMIC-IV Model Inference Latency Benchmark Report

**Clinical Safety Latency Budget**: `< 50.0 ms` per sample  
**Feature Count**: `28` | **Batch Size**: `256` samples  
**Overall Budget Compliance**: **PASS**

## Single-Sample & Batch Inference Latency

| Model | Single Mean (ms) | Single P95 (ms) | Single P99 (ms) | Batch Mean (ms) | Batch Per-Sample (ms) | Budget (<50ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| Logistic Regression | 0.499 | 0.692 | 0.939 | 0.545 | 0.0021 | **PASS** |
| Random Forest | 7.688 | 10.227 | 11.699 | 7.895 | 0.0308 | **PASS** |
| LightGBM | 0.522 | 0.762 | 1.053 | 1.660 | 0.0065 | **PASS** |
| XGBoost | 0.328 | 0.435 | 0.638 | 0.891 | 0.0035 | **PASS** |
