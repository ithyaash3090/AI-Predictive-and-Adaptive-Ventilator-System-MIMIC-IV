# ICU Ventilation Monitor - Clinician & Operator User Manual

This guide describes how to operate the **ICU Ventilation Monitor** clinical dashboard (`http://127.0.0.1:8000/`) for retrospective MIMIC-IV patient review, bounded adaptive control, closed-loop lung simulation, and pure-physiology disease breakdown.

---

## 1. Launching the Clinical Station

Start the FastAPI backend from the repository root:

```powershell
python -m uvicorn src.web.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/` in Chrome, Edge, or Firefox. The header status indicator displays `STATION ACTIVE` along with a comparative model selector dropdown and an opt-in alert audio mute/unmute toggle (muted by default).

---

## 2. Dashboard Tabs & Clinical Workflows

### Tab 1: ICU Patient Monitor
1. **Active ICU Stay Selector**: Choose any MIMIC-IV stay ordered by deterioration risk. Demographic chips display `Subject ID`, `Age / Sex`, `Predicted Body Weight (PBW)`, `ICU Stay`, and held-out diagnoses.
2. **Predictive Risk Engine**: Displays the 4-6 hour respiratory deterioration risk percentage, clinical urgency tier (`NORMAL`, `GUARDED`, `HIGH RISK`, `CRITICAL DETERIORATION`), dynamic early warning lead-time window, and ranked **Top Clinical Risk Drivers** (`#clinical-drivers-panel`).
3. **Bedside Telemetry Grid & Longitudinal Chart**: Displays 8 vital/ventilator tiles (`SpO2`, `FiO2`, `PEEP`, `Driving Pressure`, `Tidal Volume`, `Respiratory Rate`, `ROX Index`, `MAP`) with interactive clinical indicator tooltips and a dual-axis longitudinal chart (`SpO2 / FiO2` vs `PEEP / Driving Pressure`).
4. **Adaptive Recommendation & Clinician Supervision**:
   - Compares current vs ARDSNet-bounded proposed settings (`FiO2`, `PEEP`, `Vt`, `RR`).
   - Switch between **Autonomous**, **Supervised**, and **Manual** override modes.
   - Clicking **Approve & Apply** opens the affirmative clinician confirmation modal (`Confirm` / `Cancel`) and logs the action via `/api/action/log`.

### Tab 2: Model Benchmarks
- Displays 5-fold patient-level `GroupKFold` comparative performance (`AUROC`, `AUPRC`, `Sensitivity`, `Specificity`, `Precision`, `F1`, `Brier`) across **Logistic Regression**, **Random Forest**, **LightGBM**, and **XGBoost**, overlaid ROC curves, and top predictive features.

### Tab 3: Lung Simulator Sandbox
- Interactive 2-compartment alveolar mechanics and Berggren shunt simulation (`Play` / `Pause` / `Reset`).
- Compares **Fixed Standard Settings** vs **AI Adaptive Bounded Control** across 24-hour acute lung injury scenarios, highlighting hypoxemic hours (`SpO2 < 88%`) and high driving pressure hours (`Delta P > 14 cmH2O`).

### Tab 4: Safety & Guardrails
- Reviews the 7-point ARDSNet clinical safety verification checklist (`4.0 <= Vt <= 8.0 mL/kg PBW`, `Pplat <= 30 cmH2O`, `Delta P <= 14 cmH2O`, `|Delta FiO2| <= 0.10`, `|Delta PEEP| <= 2.0 cmH2O`, clinician confirmation, and manual override fallback).

### Tab 5: Patient Disease Breakdown
- Enter any MIMIC-IV `subject_id` (or click a quick-sample patient) to execute zero-leakage Stage 1-3 pure-physiology respiratory screening, predicted etiology breakdown, held-out MIMIC-IV ICD comparison, and bounded ventilator guidance.
