# MIMIC-IV Driving Pressure Validation & ARDSNet Strain Audit Report

Validates `Driving Pressure (Delta P) = Plateau Pressure - PEEP` arithmetic consistency, clipping bounds `[0, 40] cmH2O`, paradoxical negative deltas (`Pplat < PEEP`), and ARDSNet lung-protective strain stratification.

## Cohort: `processed_mimic_cohort.csv`

### 1. Arithmetic & Boundary Integrity

| Validation Metric | Value |
| :--- | ---: |
| Total Cohort Rows | 10,099 |
| Rows with Both Pplat & PEEP | 2,130 |
| Stored Driving Pressure Records | 2,130 |
| Arithmetic Mismatches (`|clipped(Pplat-PEEP) - DP| > 1e-4`) | 0 |
| Maximum Absolute Discrepancy (cmH2O) | 0.000000 |
| Out-of-Bounds Records (`< 0` or `> 40 cmH2O`) | 0 |
| Paradoxical Negative Deltas (`Pplat < PEEP`) | 6 |
| Missing Pplat (when PEEP present) | 1,886 |
| Validation Status | **PASS** |

### 2. ARDSNet Lung-Protective Strain Stratification

| Strain Category | Threshold | Ventilator Hours | Percentage |
| :--- | :--- | ---: | ---: |
| Protective | `<= 14.0 cmH2O` | 1,719 | 80.7% |
| Elevated Risk | `14.0 < Delta P <= 18.0 cmH2O` | 320 | 15.0% |
| Severe Barotrauma Risk | `> 18.0 cmH2O` | 91 | 4.3% |

## Cohort: `respiratory_cohort.csv`

### 1. Arithmetic & Boundary Integrity

| Validation Metric | Value |
| :--- | ---: |
| Total Cohort Rows | 7,324 |
| Rows with Both Pplat & PEEP | 1,844 |
| Stored Driving Pressure Records | 1,844 |
| Arithmetic Mismatches (`|clipped(Pplat-PEEP) - DP| > 1e-4`) | 0 |
| Maximum Absolute Discrepancy (cmH2O) | 0.000000 |
| Out-of-Bounds Records (`< 0` or `> 40 cmH2O`) | 0 |
| Paradoxical Negative Deltas (`Pplat < PEEP`) | 6 |
| Missing Pplat (when PEEP present) | 1,594 |
| Validation Status | **PASS** |

### 2. ARDSNet Lung-Protective Strain Stratification

| Strain Category | Threshold | Ventilator Hours | Percentage |
| :--- | :--- | ---: | ---: |
| Protective | `<= 14.0 cmH2O` | 1,483 | 80.4% |
| Elevated Risk | `14.0 < Delta P <= 18.0 cmH2O` | 277 | 15.0% |
| Severe Barotrauma Risk | `> 18.0 cmH2O` | 84 | 4.6% |
