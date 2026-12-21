# Master Academic Defense & Exhibition Slide Deck (Weeks 1 - 12)

**Project:** AI-Powered Adaptive and Predictive Ventilation Support System for ICU Patients  
**Team:** Manju, Thiyaa, Mithun, Ithyaash  
**Milestone:** Week 12 Project Defense & Live Demonstration Runbook  

---

## Slide 1: Title & Clinical Motivation (Manju)
- **Problem**: Mechanically ventilated ICU patients can deteriorate rapidly between rounds; conventional reactive alarms suffer 85-95% false-alarm fatigue.
- **Objective**: Predict acute respiratory deterioration 4-6 hours ahead and pair predictions with ARDSNet-bounded adaptive control.

## Slide 2: MIMIC-IV Cohort Engineering & Data Pipeline (Mithun)
- **Source**: MIMIC-IV v2.2 Demo (`hosp` + `icu` tables) -> `10,099` hourly rows across `139` ICU stays and `100` patients.
- **Strict Leakage Isolation**: Zero ICD/target leakage into physiological features; patient-level `GroupKFold (k=5)` splitting by `subject_id`.

## Slide 3: Temporal Feature Engineering (Mithun & Ithyaash)
- **Derived Clinical Indices**: `SpO2/FiO2 (S/F)`, `PaO2/FiO2 (P/F)`, `ROX Index`, Driving Pressure (`Pplat - PEEP`), PBW-normalized `Vt`.
- **Causal Rolling & Delta Features**: 3-hour causal rolling means/std and rates of change without future lookahead leakage.

## Slide 4: Comparative ML Modeling & Specificity Calibration (Ithyaash)
- **Models Evaluated**: Logistic Regression (L2), Random Forest, LightGBM (inner-fold early stopping), XGBoost (`scale_pos_weight`).
- **Alarm Fatigue Suppression**: Probability threshold calibration targeting `>= 95%` specificity (`96.47%` specificity on XGBoost, `3.83` hours average lead time).

## Slide 5: Model Evaluation, Calibration & Explainability (Manju)
- **Benchmark Results**: Comparative ROC/PR curves, Brier reliability diagrams, SHAP predictor rankings (`S/F ratio`, `P/F ratio`, `FiO2`, `Driving Pressure`, `Lactate`).
- **Artifacts**: Publication-grade tables (`outputs/final_benchmark.md`, `docs/paper_tables.md`) and 300-DPI PNG/SVG figures (`outputs/figures/`).

## Slide 6: ARDSNet Bounded Adaptive Control Theory (Ithyaash)
- **Hard Physiological Envelopes**: `4.0 <= Vt <= 8.0 mL/kg PBW`, `Pplat <= 30 cmH2O`, `Delta P <= 14 cmH2O`.
- **Rate-of-Change Limiters**: `|Delta FiO2| <= 0.10`, `|Delta PEEP| <= 2.0 cmH2O`, `|Delta Vt| <= 50 mL` per cycle.
- **Tiered Clinician Governance**: `AUTONOMOUS`, `SUPERVISED`, and instantaneous `MANUAL` emergency freeze fallback.

## Slide 7: Closed-Loop 2-Compartment Lung Simulator (Ithyaash & Mithun)
- **Mechanics**: Parallel fast/slow alveolar compartments (`tau = R * C`), regional volume split, and auto-PEEP estimation.
- **Gas Exchange**: Classic Berggren shunt equation `CaO2 = Cc'O2 * (1 - Qs/Qt) + CvO2 * (Qs/Qt)` with PEEP recruitment.
- **24h Acute Lung Injury Outcome**: Eliminated severe hypoxemic hours (`0 vs 1 hr`) and cut excessive driving pressure exposure by 50% (`4 vs 8 hrs`).

## Slide 8: Bedside Clinical Dashboard & Real-Time Architecture (Thiyaa & Ithyaash)
- **Backend**: FastAPI REST (`/api/patient/telemetry`, `/api/recommendations`, `/api/benchmark`, `/api/simulation/run`) + WebSocket `/ws/telemetry` + CORS/timing middleware.
- **Frontend**: Matte clinical slate UI, SVG risk gauge, clinical drivers panel, dual-axis Chart.js telemetry, confirmation modal, and Patient Disease Breakdown tab.

## Slide 9: Automated Verification & Quality Assurance (All Team Members)
- **CI Gates**: Zero-emoji compliance, syntax checks across 179+ Python files, 420+ unit & end-to-end integration tests, and clinical safety/latency budgets.

## Slide 10: Live Demonstration Runbook (All Team Members)
1. Launch `python -m uvicorn src.web.app:app --host 127.0.0.1 --port 8000`.
2. Demonstrate **ICU Patient Monitor** (select high-risk stay, inspect risk drivers, test confirmation modal & manual override).
3. Switch to **Model Benchmarks** and **Lung Simulator Sandbox** (Play 24h Fixed vs AI Adaptive run).
4. Open **Patient Disease Breakdown** and screen a sample `subject_id` (e.g., `10026255` or `10014729`).
