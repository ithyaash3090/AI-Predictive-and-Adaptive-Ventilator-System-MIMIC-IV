# MIMIC-IV Ventilator Flow-Sheet Data Cleaning Report

**Source Telemetry**: `mimic-iv-demo-dataset\mimic-iv-clinical-database-demo-2.2\icu\chartevents.csv\chartevents.csv`

## 1. Unit Normalization & Physiological Range Quarantine

| Item ID | Parameter | Unit | Raw Rows | Units Normalized | Out-of-Range Quarantined | Valid After Cleaning |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| 223835 | FiO2 | % | 1,746 | 0 | 3 | 1,743 |
| 220339 | PEEP Set | cmH2O | 1,447 | 0 | 0 | 1,447 |
| 224700 | Total PEEP Level | cmH2O | 490 | 0 | 0 | 490 |
| 224684 | Tidal Volume (Set) | mL | 769 | 0 | 6 | 763 |
| 224685 | Tidal Volume (Observed) | mL | 1,331 | 0 | 12 | 1,319 |
| 224695 | Peak Inspiratory Pressure | cmH2O | 1,319 | 0 | 7 | 1,312 |
| 224696 | Plateau Pressure | cmH2O | 510 | 0 | 1 | 509 |
| 224687 | Minute Volume | L/min | 1,359 | 0 | 2 | 1,357 |
| **TOTAL** | **All Ventilator Items** | - | **8,971** | **0** | **31** | **8,940** |

## 2. Duplicate Charted Settings & Reconciliation

| Metric | Count |
| :--- | ---: |
| Hourly Ventilator Grid Rows | 1,810 |
| Exact Timestamp Duplicates | 0 |
| Intra-Hour Duplicate Readings Merged (Median) | 236 |
| PEEP Paired Records (Total vs Set) | 484 |
| PEEP Conflicts Flagged (|Total - Set| > 5 cmH2O) | 1 |
| Tidal Volume Paired Records (Obs vs Set) | 703 |
| Tidal Volume Conflicts Flagged (|Obs - Set| > 150 mL) | 54 |

## 3. Lung-Mechanics Consistency Assertions

Enforces `Peak Inspiratory Pressure >= Plateau Pressure >= PEEP` and valid `Driving Pressure = Pplat - PEEP` (`0 < DP <= 50 cmH2O`).

| Consistency Check | Quarantined Records |
| :--- | ---: |
| PIP < Plateau Pressure | 6 |
| Plateau Pressure < PEEP | 0 |
| PIP < PEEP | 0 |
| Invalid Driving Pressure (<= 0 or > 50 cmH2O) | 1 |
| **Total Hourly Rows Impacted by Mechanics Quarantine** | **7** |
| **Valid Driving Pressure Measurements After Cleaning** | **506** |
