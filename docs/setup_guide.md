# Fresh Clone Setup & Verification Guide

This guide documents end-to-end installation, dataset verification, test execution, and local deployment on a clean workstation.

---

## 1. Prerequisites
- **Python**: 3.10 or newer (tested on Python 3.12)
- **Git**: 2.35+
- **Dataset**: `mimic-iv-demo-dataset/mimic-iv-clinical-database-demo-2.2/` included for demo validation (full MIMIC-IV v2.2 requires credentialed PhysioNet access).

---

## 2. Clone and Install Dependencies

```powershell
git clone https://github.com/ithyaash3090/AI-Predictive-and-Adaptive-Ventilator-System-MIMIC-IV.git
cd AI-Predictive-and-Adaptive-Ventilator-System-MIMIC-IV
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 3. Environment & Dependency Verification

Run the automated setup, path, web asset, and dependency audit scripts:

```powershell
python scripts/verify_all.py
python scripts/audit_dependencies.py
```

---

## 4. Pipeline Execution

1. **Extract hourly cohort**:
   ```powershell
   python scripts/build_dataset.py
   ```
2. **Train and benchmark 4 models (5-fold patient-level GroupKFold)**:
   ```powershell
   python scripts/train_models.py
   ```
3. **Run 24-hour closed-loop physiological simulation**:
   ```powershell
   python scripts/run_simulation.py
   ```
4. **Verify prediction schema & bounds**:
   ```powershell
   python scripts/verify_predictions.py
   ```

---

## 5. Full Quality & Unit Test Verification

Run the complete CI pre-flight check suite (syntax compilation, zero-emoji compliance, system verification, full unit test suite, and performance/clinical safety budgets):

```powershell
python scripts/run_quality_checks.py
```

---

## 6. Start the Web Dashboard

```powershell
python -m uvicorn src.web.app:app --host 127.0.0.1 --port 8000
```

Visit `http://127.0.0.1:8000/` in your browser.
