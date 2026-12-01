# MIMIC-IV Cohort Summary Table (Table 1)

**Source Dataset**: `outputs\processed_mimic_cohort.csv`  
**Stratification**: Overall Cohort vs Deterioration Event Stays vs Stable Stays (No Deterioration Event)  
**Summary Convention**: Continuous physiology reported as `Median [IQR]`; Predicted Body Weight as `Mean +/- SD`

| Characteristic | Overall Cohort | Deterioration Event Stays | Stable Stays |
| :--- | :--- | :--- | :--- |
| **Sample Size** | | | |
| Unique Patients (n) | 100 | 53 | 57 |
| Total ICU Stays (n) | 139 | 63 | 76 |
| Hourly Monitoring Records (n) | 10,099 | 6,226 | 3,873 |
| **Demographics** | | | |
| Age, years (Median [IQR]) | 63.0 [52.0 - 72.0] | 61.0 [51.5 - 70.0] | 63.5 [53.0 - 78.0] |
| Gender (% Female / % Male) | 45.3% F / 54.7% M | 31.7% F / 68.3% M | 56.6% F / 43.4% M |
| Predicted Body Weight, kg (Mean +/- SD) | 63.7 +/- 7.0 | 65.6 +/- 6.6 | 62.1 +/- 7.0 |
| **Baseline Clinical Physiology & Mechanics** | | | |
| Heart Rate (bpm) | 89.0 [77.0 - 102.0] | 90.0 [79.0 - 104.0] | 87.0 [73.5 - 99.0] |
| Respiratory Rate (insp/min) | 19.0 [16.0 - 23.0] | 19.0 [16.0 - 23.0] | 20.0 [16.0 - 23.0] |
| SpO2 (%) | 97.0 [95.0 - 99.0] | 97.0 [95.0 - 99.0] | 97.0 [95.0 - 98.0] |
| MAP (mmHg) | 76.0 [68.0 - 85.0] | 74.7 [67.0 - 84.0] | 77.0 [69.0 - 88.0] |
| FiO2 (fraction) | 0.40 [0.40 - 0.50] | 0.40 [0.40 - 0.50] | 0.35 [0.30 - 0.40] |
| PEEP (cmH2O) | 5.0 [5.0 - 8.0] | 5.0 [5.0 - 8.0] | 5.0 [5.0 - 5.0] |
| Driving Pressure (cmH2O) | 11.0 [9.0 - 14.0] | 11.0 [9.0 - 14.0] | 11.0 [9.0 - 12.0] |
| SpO2/FiO2 Ratio | 242.5 [194.0 - 250.0] | 240.0 [190.0 - 250.0] | 277.1 [245.0 - 326.7] |
| ROX Index | 11.88 [9.09 - 15.47] | 11.36 [8.73 - 14.74] | 14.87 [12.25 - 17.54] |
| **Comorbidity Prevalence (%)** | | | |
| Acute Respiratory Failure | 29.5% (41) | 52.4% (33) | 10.5% (8) |
| ARDS | 3.6% (5) | 4.8% (3) | 2.6% (2) |
| Pneumonia | 18.7% (26) | 22.2% (14) | 15.8% (12) |
| COPD | 10.8% (15) | 11.1% (7) | 10.5% (8) |
| Sepsis | 18.7% (26) | 22.2% (14) | 15.8% (12) |
