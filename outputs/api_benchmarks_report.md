# API Endpoint Latency & Simulation Telemetry Bounds Report

## Executive Summary

- **Endpoints Benchmarked**: 5 (All HTTP 200: Yes)
- **Clinical Simulation Scenarios Validated**: 4 (All Bounds Passed: Yes)

## Table 1: FastAPI Endpoint Latency Summary (TestClient, ms)

| Endpoint | Runs | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) | Min / Max (ms) | Status |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `GET /api/patients` | 15 | 44.622 | 78.191 | 80.609 | 49.869 | 39.38 / 81.21 | PASS |
| `GET /api/patient/{stay_id}` | 15 | 20.858 | 24.468 | 26.249 | 21.366 | 19.57 / 26.69 | PASS |
| `GET /api/benchmark` | 15 | 4.433 | 4.991 | 5.241 | 4.389 | 3.93 / 5.30 | PASS |
| `POST /api/adaptive/recommend` | 15 | 4.746 | 5.178 | 5.289 | 4.635 | 4.01 / 5.32 | PASS |
| `POST /api/simulation/run` | 15 | 15.779 | 38.776 | 39.533 | 19.819 | 14.54 / 39.72 | PASS |

## Table 2: Simulation Telemetry & Safety Bounds Validation

| Clinical Scenario | Steps | SpO2 (%) | PaO2 (mmHg) | FiO2 | PEEP (cmH2O) | Vt (mL/kg) | Bounds |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Normal (24h ALI) | 24 | [89.2, 98.5] | [58.2, 124.1] | [0.30, 0.35] | [5.0, 9.0] | [5.43, 6.86] | PASS |
| ARDS (24h ALI) | 24 | [89.2, 98.5] | [58.2, 124.1] | [0.30, 0.35] | [5.0, 9.0] | [5.43, 6.86] | PASS |
| COPD (24h ALI) | 24 | [89.2, 98.5] | [58.2, 124.1] | [0.30, 0.35] | [5.0, 9.0] | [5.43, 6.86] | PASS |
| Severe Hypoxemia (24h ALI) | 24 | [89.2, 98.5] | [58.2, 124.1] | [0.30, 0.35] | [5.0, 9.0] | [5.43, 6.86] | PASS |
