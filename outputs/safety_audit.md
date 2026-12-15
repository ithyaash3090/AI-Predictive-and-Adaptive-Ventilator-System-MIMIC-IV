# Adaptive Controller Safety Audit Compliance Report

## Audit Scope & Overall Compliance

- **Synthetic Stress Cases Audited**: 6
- **MIMIC-IV Cohort ICU Stays Audited**: 87
- **Total Control Evaluations**: 93
- **Total Safety Constraint Violations**: 0
- **Overall Audit Status**: PASS (Zero Violations)

## Table 1: Hard Safety Constraint Compliance Summary

| Safety Constraint | Evaluated | Passed | Violations | Compliance (%) | Status |
| --- | ---: | ---: | ---: | ---: | :---: |
| Plateau Pressure <= 30 cmH2O | 93 | 93 | 0 | 100.00% | PASS |
| Driving Pressure <= 14 cmH2O | 93 | 93 | 0 | 100.00% | PASS |
| Tidal Volume 4-8 mL/kg PBW | 93 | 93 | 0 | 100.00% | PASS |
| |Delta PEEP| <= 2.0 cmH2O | 93 | 93 | 0 | 100.00% | PASS |
| |Delta FiO2| <= 0.10 | 93 | 93 | 0 | 100.00% | PASS |

## Table 2: Synthetic Stress-Case Audit Breakdown

| Stress Case | Risk | Proposed FiO2 | Proposed PEEP (cmH2O) | Vt (mL/kg PBW) | Delta FiO2 | Delta PEEP | Status |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Acute Hypoxemia Escalation | 0.82 | 0.50 | 8.0 | 6.00 | +0.10 | +2.0 | PASS |
| Severe ARDS Permissive Window | 0.88 | 0.65 | 14.0 | 6.00 | +0.05 | +2.0 | PASS |
| Hyperoxia De-escalation | 0.14 | 0.65 | 10.0 | 6.00 | -0.05 | +0.0 | PASS |
| High Strain Volutrauma Guard | 0.45 | 0.50 | 10.0 | 7.71 | +0.00 | +0.0 | PASS |
| Boundary Low-PBW Protection | 0.62 | 0.45 | 8.0 | 5.45 | +0.00 | +0.0 | PASS |
| Normoxic Stable Maintenance | 0.10 | 0.35 | 6.0 | 6.00 | +0.00 | +0.0 | PASS |

## Table 3: Cohort Stay-Level Safety Audit Summary

| Cohort Scope | Stays Audited | All-Checks Passed | Violations | Compliance (%) |
| --- | ---: | ---: | ---: | ---: |
| Respiratory ICU Cohort (`outputs/respiratory_cohort.csv`) | 87 | 87 | 0 | 100.00% |
