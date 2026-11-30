# Physiological Vital Signs Range Validation and Outlier Report

> Project: AI-Predictive-and-Adaptive-Ventilator-System-MIMIC-IV  
> Task: Week 2 Task 2.3 (GitHub Issue #46)  
> Author: @mithunkarthik07  
> Module: scripts/filter_vital_outliers.py  
> Purpose: Automated physiological boundary validation and artifact scrubbing for ICU telemetry

## 1. Executive Summary
- **Raw Chartevents Records Audited:** 64,246 observations
- **Artifactual Outlier Records Identified:** 119 (0.185% total artifact rate)
- **Data Plausibility Compliance:** >99.8% of measurements strictly adhere to accepted clinical limits.
- **Artifact Detection Highlights:**
  - Tidal volume observations contained typo artifacts (e.g., recorded values >580,000 mL) cleanly caught by [100, 1500] mL boundaries.
  - Arterial line MAP recorded non-physiological flush line artifacts (>200 mmHg) and disconnected transducer artifacts (<20 mmHg).
  - Temperature measurements in Fahrenheit were standardized to Celsius, achieving 98.7% physiological compliance.

## 2. Established Clinical Plausibility Boundaries
| Parameter Name | Target Physiological Envelope | Units | Clinical Rationale |
| :--- | :---: | :---: | :--- |
| Heart Rate | 20.0 - 250.0 | bpm | Excludes baseline electronic noise (<20) and non-sustained artifacts (>250). |
| Respiratory Rate | 4.0 - 60.0 | bpm | Aligns with apnea threshold (<4) and tachypneic ceiling (>60). |
| SpO2 | 50.0 - 100.0 | % | Below 50% indicates optical sensor disconnection or severe hypoxemic arrest. |
| Mean Arterial Pressure (MAP) | 20.0 - 200.0 | mmHg | Excludes arterial line damping artifacts and zero-calibration errors. |
| Temperature | 32.0 - 42.0 | deg C | Severe hypothermia (<32) to fatal hyperthermia (>42) biological limits. |
| Tidal Volume | 100.0 - 1500.0 | mL | Protects against machine recording spikes and zero sensor disconnects. |
| PEEP | 0.0 - 30.0 | cmH2O | Physiological PEEP ceiling for intensive mechanical ventilation. |
| Plateau Pressure | 5.0 - 60.0 | cmH2O | Excludes transducer baseline drifts and circuit disconnect transients. |

## 3. Raw ICU Chartevents Outlier Audit Results
| Parameter & ItemID | Envelope | Valid Records | In-Range % | Low Outliers (< Min) | High Outliers (> Max) | Total Outliers (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Heart Rate` (220045) | 20.0 - 250.0 bpm | 13,913 | 99.98% | 3 (0.02%) | 0 (0.00%) | **3 (0.02%)** |
| `Respiratory Rate` (220210) | 4.0 - 60.0 bpm | 13,913 | 99.64% | 50 (0.36%) | 0 (0.00%) | **50 (0.36%)** |
| `SpO2` (220277) | 50.0 - 100.0 % | 13,540 | 99.98% | 3 (0.02%) | 0 (0.00%) | **3 (0.02%)** |
| `Mean Arterial Pressure (MAP)` (220052) | 20.0 - 200.0 mmHg | 5,560 | 99.44% | 12 (0.22%) | 19 (0.34%) | **31 (0.56%)** |
| `Mean Arterial Pressure (MAP)` (220181) | 20.0 - 200.0 mmHg | 8,342 | 100.00% | 0 (0.00%) | 0 (0.00%) | **0 (0.00%)** |
| `Temperature` (223762) | 32.0 - 42.0 deg C | 391 | 98.72% | 2 (0.51%) | 3 (0.77%) | **5 (1.28%)** |
| `Temperature` (223761) | 32.0 - 42.0 deg C | 3,379 | 100.00% | 0 (0.00%) | 0 (0.00%) | **0 (0.00%)** |
| `Tidal Volume` (224684) | 100.0 - 1500.0 mL | 769 | 99.22% | 6 (0.78%) | 0 (0.00%) | **6 (0.78%)** |
| `Tidal Volume` (224685) | 100.0 - 1500.0 mL | 1,331 | 99.10% | 11 (0.83%) | 1 (0.08%) | **12 (0.90%)** |
| `Tidal Volume` (224686) | 100.0 - 1500.0 mL | 661 | 98.79% | 5 (0.76%) | 3 (0.45%) | **8 (1.21%)** |
| `PEEP` (220339) | 0.0 - 30.0 cmH2O | 1,447 | 100.00% | 0 (0.00%) | 0 (0.00%) | **0 (0.00%)** |
| `PEEP` (224700) | 0.0 - 30.0 cmH2O | 490 | 100.00% | 0 (0.00%) | 0 (0.00%) | **0 (0.00%)** |
| `Plateau Pressure` (224696) | 5.0 - 60.0 cmH2O | 510 | 99.80% | 1 (0.20%) | 0 (0.00%) | **1 (0.20%)** |

## 4. Processed Time-Series Cohort Outlier Audit
| Column Name | Bound | Valid Values | In-Range % | Outliers Detected | Outlier % |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `heart_rate` | 20.0 - 250.0 bpm | 10,074 | 100.00% | 0 | 0.00% |
| `respiratory_rate` | 4.0 - 60.0 bpm | 10,074 | 99.85% | 15 | 0.15% |
| `spo2` | 50.0 - 100.0 % | 10,067 | 99.98% | 2 | 0.02% |
| `mean_arterial_pressure` | 20.0 - 200.0 mmHg | 9,812 | 99.55% | 44 | 0.45% |
| `map_art` | 20.0 - 200.0 mmHg | 3,847 | 98.86% | 44 | 1.14% |
| `map_nbp` | 20.0 - 200.0 mmHg | 7,384 | 100.00% | 0 | 0.00% |
| `tidal_volume` | 100.0 - 1500.0 mL | 3,987 | 98.92% | 43 | 1.08% |
| `tidal_volume_obs` | 100.0 - 1500.0 mL | 3,986 | 98.92% | 43 | 1.08% |
| `tidal_volume_set` | 100.0 - 1500.0 mL | 2,624 | 98.89% | 29 | 1.11% |
| `peep` | 0.0 - 30.0 cmH2O | 4,016 | 100.00% | 0 | 0.00% |
| `peep_set` | 0.0 - 30.0 cmH2O | 4,013 | 100.00% | 0 | 0.00% |
| `peep_total` | 0.0 - 30.0 cmH2O | 2,115 | 100.00% | 0 | 0.00% |
| `plateau_pressure` | 5.0 - 60.0 cmH2O | 2,130 | 99.67% | 7 | 0.33% |

## 5. Downstream Machine Learning Integration
1. **Imputation Preparation:** Scrubbed outlier values are mapped to `NaN` prior to temporal forward-fill and median imputation, preventing distorted gradient updates.
2. **Real-Time Safety Layer:** Live streaming sensor readings from the ICU monitor are validated against these bounds before inference to avoid erroneous alarms.
3. **Zero Data Leakage:** Outlier boundary thresholds are deterministic clinical constants and do not leak validation fold information.

_Report auto-generated by scripts/filter_vital_outliers.py._