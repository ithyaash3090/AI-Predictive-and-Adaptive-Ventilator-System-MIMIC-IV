"""
Physiological Respiratory Simulator for ICU Mechanical Ventilation.
Implements a 2-compartment mathematical lung mechanics model (fast/slow alveolar
compartments), explicit Berggren shunt equation gas-exchange coupling
(CaO2 = Cc'O2*(1 - Qs/Qt) + CvO2*(Qs/Qt)), and closed-loop comparison with
BoundedAdaptiveVentilatorController.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from src.adaptive.airflow import solve_breath
from src.adaptive.controller import (
    BoundedAdaptiveVentilatorController,
    VentilatorSettings,
)


@dataclass
class PatientLungState:
    compliance_ml_cmh2o: float   # Respiratory system compliance (mL / cmH2O)
    airway_resistance: float     # Airway resistance (cmH2O / (L/s))
    shunt_fraction_base: float   # Baseline intrapulmonary shunt fraction (0.05 - 0.50)
    dead_space_ml: float         # Anatomical + alveolar dead space (mL)
    hb_g_dl: float = 12.0        # Hemoglobin (g/dL)
    svo2: float = 0.68           # Mixed venous oxygen saturation (fraction)
    vco2_ml_min: float = 220.0   # Metabolic CO2 production (mL/min)
    hco3_meq_l: float = 24.0     # Serum bicarbonate (mEq/L)
    pbw_kg: float = 70.0         # Predicted body weight


@dataclass
class TwoCompartmentMechanics:
    """2-compartment alveolar mechanics breakdown (fast vs slow units)."""
    effective_compliance: float
    c_fast_ml_cmh2o: float
    c_slow_ml_cmh2o: float
    r_fast_cmh2o_l_s: float
    r_slow_cmh2o_l_s: float
    tau_fast_s: float
    tau_slow_s: float
    vt_fast_ml: float
    vt_slow_ml: float
    auto_peep: float
    plateau_pressure: float
    driving_pressure: float
    peak_insp_pressure: float
    peak_inflow_l_min: float
    end_expiratory_flow_l_min: float

    def to_dict(self) -> Dict[str, float]:
        """Serialize mechanics output to dictionary."""
        return asdict(self)


def compute_two_compartment_mechanics(
    settings: VentilatorSettings,
    patient: PatientLungState,
    fast_compliance_share: float = 0.65,
    slow_resistance_multiplier: float = 3.0,
    inspiration_s: Optional[float] = None,
) -> TwoCompartmentMechanics:
    """
    Compute 2-compartment (parallel fast/slow alveolar unit) mechanics,
    time constants (tau = R * C), regional tidal volume split, auto-PEEP,
    plateau pressure, and driving pressure.
    """
    if not 0.1 <= fast_compliance_share <= 0.9:
        raise ValueError(f"fast_compliance_share must be in [0.1, 0.9], got {fast_compliance_share}")

    peep_delta = max(0.0, settings.peep - 5.0)
    peep_recruitment_factor = 1.0 + 0.04 * peep_delta - 0.001 * (peep_delta ** 2)
    effective_compliance = float(
        np.clip(patient.compliance_ml_cmh2o * peep_recruitment_factor, 10.0, 100.0)
    )

    if settings.respiratory_rate <= 0:
        raise ValueError("Respiratory rate must be positive")
    # The synthetic hourly scenarios assume a 1:2 ratio unless time is specified.
    breath = solve_breath(
        settings.tidal_volume_ml, settings.respiratory_rate,
        inspiration_s if inspiration_s is not None else 20 / settings.respiratory_rate,
        effective_compliance, patient.airway_resistance,
        pattern="pressure" if settings.mode == "PCV" else "constant",
        fast_share=fast_compliance_share, slow_multiplier=slow_resistance_multiplier,
    )
    c_fast, c_slow = (c * 1000 for c in breath.compliance)
    r_fast, r_slow = breath.resistance
    tau_fast, tau_slow = breath.tau
    vt_fast, vt_slow = (v * 1000 for v in breath.tidal_l)
    driving_pressure = settings.tidal_volume_ml / effective_compliance
    auto_peep = breath.auto_peep
    plateau_pressure = settings.peep + auto_peep + driving_pressure
    _, peak_flow, _ = breath.inspiration(0.0)
    _, _, end_pressure = breath.inspiration(breath.inspiration_s)
    peak_insp_pressure = settings.peep + float(end_pressure)
    _, end_flow, _ = breath.expiration(breath.cycle_s - breath.inspiration_s)

    return TwoCompartmentMechanics(
        effective_compliance=round(effective_compliance, 2),
        c_fast_ml_cmh2o=round(c_fast, 2),
        c_slow_ml_cmh2o=round(c_slow, 2),
        r_fast_cmh2o_l_s=round(r_fast, 2),
        r_slow_cmh2o_l_s=round(r_slow, 2),
        tau_fast_s=round(tau_fast, 3),
        tau_slow_s=round(tau_slow, 3),
        vt_fast_ml=round(vt_fast, 1),
        vt_slow_ml=round(vt_slow, 1),
        auto_peep=round(auto_peep, 2),
        plateau_pressure=round(plateau_pressure, 1),
        driving_pressure=round(driving_pressure, 1),
        peak_insp_pressure=round(peak_insp_pressure, 1),
        peak_inflow_l_min=round(float(peak_flow) * 60, 2),
        end_expiratory_flow_l_min=round(float(end_flow) * 60, 2),
    )


def compute_berggren_shunt_gas_exchange(
    fio2: float,
    peep: float,
    paco2: float,
    patient: PatientLungState,
) -> Dict[str, float]:
    """
    Compute arterial oxygenation via the Berggren shunt equation:
      CaO2 = Cc'O2 * (1 - Qs/Qt) + CvO2 * (Qs/Qt)
    with PEEP-responsive alveolar recruitment reducing effective shunt fraction.
    """
    peep_delta = max(0.0, peep - 5.0)
    effective_shunt = float(np.clip(patient.shunt_fraction_base * math.exp(-0.08 * peep_delta), 0.05, 0.65))

    p_atm = 760.0
    p_h2o = 47.0
    rq = 0.8
    p_alv_o2 = max(35.0, (p_atm - p_h2o) * fio2 - (paco2 / rq))

    # Capillary oxygen content Cc'O2 (mL O2 / dL blood)
    cc_prime_o2 = 1.34 * patient.hb_g_dl * 1.0 + 0.0031 * p_alv_o2

    # Mixed venous oxygen content CvO2
    pv_o2 = 36.0
    cv_o2 = 1.34 * patient.hb_g_dl * patient.svo2 + 0.0031 * pv_o2

    # Berggren shunt equation
    ca_o2 = cc_prime_o2 * (1.0 - effective_shunt) + cv_o2 * effective_shunt

    max_hb_capacity = max(1e-6, 1.34 * patient.hb_g_dl)
    sao2_fraction = float(np.clip((ca_o2 - 0.0031 * 80.0) / max_hb_capacity, 0.50, 0.999))
    spo2 = round(sao2_fraction * 100.0, 1)

    # Invert Hill equation for PaO2
    p50 = 26.6
    n_hill = 2.7
    odds = sao2_fraction / (1.0001 - sao2_fraction)
    pao2 = float(np.clip(p50 * (odds ** (1.0 / n_hill)), 30.0, 450.0))

    return {
        "effective_shunt": round(effective_shunt, 3),
        "p_alv_o2": round(p_alv_o2, 1),
        "cc_prime_o2": round(cc_prime_o2, 3),
        "cv_o2": round(cv_o2, 3),
        "ca_o2": round(ca_o2, 3),
        "sao2_fraction": round(sao2_fraction, 4),
        "spo2": spo2,
        "pao2": round(pao2, 1),
    }


class RespiratorySimulator:
    def __init__(self, patient_state: Optional[PatientLungState] = None):
        self.patient = patient_state or PatientLungState(
            compliance_ml_cmh2o=50.0,
            airway_resistance=8.0,
            shunt_fraction_base=0.15,
            dead_space_ml=150.0,
            pbw_kg=70.0,
        )
        self.controller = BoundedAdaptiveVentilatorController()

    def calculate_mechanics_and_gas_exchange(
        self,
        settings: VentilatorSettings,
        patient: PatientLungState,
    ) -> Dict[str, float]:
        """
        Compute 2-compartment airway pressures and arterial blood gas values using
        the Berggren shunt equation and Henderson-Hasselbalch relations.
        """
        mech = compute_two_compartment_mechanics(settings=settings, patient=patient)

        minute_ventilation_l = (settings.tidal_volume_ml * settings.respiratory_rate) / 1000.0
        alv_tidal_vol = max(40.0, settings.tidal_volume_ml - patient.dead_space_ml)
        alv_ventilation_l = (alv_tidal_vol * settings.respiratory_rate) / 1000.0

        k_co2 = 0.863
        paco2 = float(np.clip((patient.vco2_ml_min * k_co2) / alv_ventilation_l, 22.0, 90.0))
        ph = float(np.clip(6.10 + math.log10(patient.hco3_meq_l / (0.0307 * paco2)), 6.95, 7.60))

        gas = compute_berggren_shunt_gas_exchange(
            fio2=settings.fio2,
            peep=settings.peep,
            paco2=paco2,
            patient=patient,
        )

        sf_ratio = gas["spo2"] / max(0.21, settings.fio2)
        pf_ratio = gas["pao2"] / max(0.21, settings.fio2)
        rox_index = sf_ratio / max(1.0, float(settings.respiratory_rate))

        return {
            "plateau_pressure": mech.plateau_pressure,
            "driving_pressure": mech.driving_pressure,
            "peak_insp_pressure": mech.peak_insp_pressure,
            "peak_inflow_l_min": mech.peak_inflow_l_min,
            "end_expiratory_flow_l_min": mech.end_expiratory_flow_l_min,
            "effective_compliance": round(mech.effective_compliance, 1),
            "auto_peep": mech.auto_peep,
            "fast_compartment_vt_ml": mech.vt_fast_ml,
            "slow_compartment_vt_ml": mech.vt_slow_ml,
            "tau_fast_s": mech.tau_fast_s,
            "tau_slow_s": mech.tau_slow_s,
            "minute_ventilation": round(minute_ventilation_l, 2),
            "paco2": round(paco2, 1),
            "ph": round(ph, 2),
            "pao2": gas["pao2"],
            "spo2": gas["spo2"],
            "ca_o2": gas["ca_o2"],
            "cc_prime_o2": gas["cc_prime_o2"],
            "cv_o2": gas["cv_o2"],
            "effective_shunt": gas["effective_shunt"],
            "sf_ratio": round(sf_ratio, 1),
            "pf_ratio": round(pf_ratio, 1),
            "rox_index": round(rox_index, 2),
            "vt_per_kg_pbw": round(settings.tidal_volume_ml / patient.pbw_kg, 2),
        }

    def run_comparative_simulation(
        self,
        scenario: str = "acute_lung_injury",
        total_steps: int = 24,
        compliance_drop_severity: float = 0.8,
        shunt_spike_severity: float = 0.8,
    ) -> Dict[str, Any]:
        """
        Run an hourly simulation comparing:
        1. Fixed Standard Ventilator Management
        2. AI-Powered Adaptive & Predictive Ventilation Support System
        """
        comp_sev = float(np.clip(compliance_drop_severity, 0.1, 1.2))
        shunt_sev = float(np.clip(shunt_spike_severity, 0.1, 1.2))
        base_comp = 58.0 if scenario == "normal" else 50.0
        base_shunt = 0.08 if scenario == "normal" else 0.12
        max_comp_drop = (14.0 if scenario == "normal" else 28.0) * (comp_sev / 0.8)
        max_shunt_spike = (0.14 if scenario == "normal" else 0.32) * (shunt_sev / 0.8)

        base_settings = VentilatorSettings(
            fio2=0.35,
            peep=5.0,
            tidal_volume_ml=480.0,
            respiratory_rate=16,
            mode="VCV",
        )

        patient_fixed = PatientLungState(
            compliance_ml_cmh2o=base_comp,
            airway_resistance=14.0 if "copd" in scenario else 8.0,
            shunt_fraction_base=base_shunt,
            dead_space_ml=150.0,
            pbw_kg=70.0,
        )
        patient_adaptive = PatientLungState(
            compliance_ml_cmh2o=base_comp,
            airway_resistance=14.0 if "copd" in scenario else 8.0,
            shunt_fraction_base=base_shunt,
            dead_space_ml=150.0,
            pbw_kg=70.0,
        )

        history_fixed: List[Dict[str, Any]] = []
        history_adaptive: List[Dict[str, Any]] = []

        curr_fixed_settings = VentilatorSettings(
            fio2=base_settings.fio2,
            peep=base_settings.peep,
            tidal_volume_ml=base_settings.tidal_volume_ml,
            respiratory_rate=base_settings.respiratory_rate,
        )
        curr_adaptive_settings = VentilatorSettings(
            fio2=base_settings.fio2,
            peep=base_settings.peep,
            tidal_volume_ml=base_settings.tidal_volume_ml,
            respiratory_rate=base_settings.respiratory_rate,
        )

        peak_comp = max(16.0, base_comp - max_comp_drop)
        peak_shunt = min(0.55, base_shunt + max_shunt_spike)

        for step in range(total_steps):
            start_step = max(2, int(round(total_steps * 0.2)))
            peak_step = max(start_step + 2, int(round(total_steps * 0.45)))
            rec_start = max(peak_step + 2, int(round(total_steps * 0.65)))
            if start_step <= step <= rec_start:
                severity = (
                    (step - start_step + 1) / max(1, peak_step - start_step + 1)
                    if step <= peak_step
                    else (rec_start - step) / max(1, rec_start - peak_step)
                )
                severity = min(1.0, max(0.0, severity))
                comp = base_comp - max_comp_drop * severity
                shunt = base_shunt + max_shunt_spike * severity
                pred_risk = 0.15 + 0.75 * min(1.0, severity * (comp_sev / 0.8))
            elif step > rec_start:
                recovery = (step - rec_start) / max(1, total_steps - rec_start)
                comp = peak_comp + (base_comp - 6.0 - peak_comp) * recovery
                shunt = peak_shunt - (peak_shunt - (base_shunt + 0.05)) * recovery
                pred_risk = 0.85 - 0.65 * recovery
            else:
                comp = base_comp
                shunt = base_shunt
                pred_risk = 0.14

            patient_fixed.compliance_ml_cmh2o = comp
            patient_fixed.shunt_fraction_base = shunt
            patient_adaptive.compliance_ml_cmh2o = comp
            patient_adaptive.shunt_fraction_base = shunt

            fixed_out = self.calculate_mechanics_and_gas_exchange(curr_fixed_settings, patient_fixed)
            history_fixed.append({
                "step": step,
                "hour": step,
                "settings": {
                    "fio2": curr_fixed_settings.fio2,
                    "peep": curr_fixed_settings.peep,
                    "tidal_volume_ml": curr_fixed_settings.tidal_volume_ml,
                    "respiratory_rate": curr_fixed_settings.respiratory_rate,
                },
                "vitals": fixed_out,
                "predicted_risk": round(pred_risk, 3),
                "lung_injury_alert": fixed_out["driving_pressure"] > 14.0 or fixed_out["spo2"] < 88.0,
            })

            adaptive_out = self.calculate_mechanics_and_gas_exchange(curr_adaptive_settings, patient_adaptive)
            rec = self.controller.evaluate_and_recommend(
                current_settings=curr_adaptive_settings,
                patient_vitals=adaptive_out,
                pbw_kg=patient_adaptive.pbw_kg,
                predicted_risk=pred_risk,
                is_ards_or_copd=True,
            )
            history_adaptive.append({
                "step": step,
                "hour": step,
                "settings": {
                    "fio2": curr_adaptive_settings.fio2,
                    "peep": curr_adaptive_settings.peep,
                    "tidal_volume_ml": curr_adaptive_settings.tidal_volume_ml,
                    "respiratory_rate": curr_adaptive_settings.respiratory_rate,
                },
                "vitals": adaptive_out,
                "predicted_risk": round(pred_risk, 3),
                "recommendation": rec,
                "lung_injury_alert": adaptive_out["driving_pressure"] > 14.0 or adaptive_out["spo2"] < 88.0,
            })

            curr_adaptive_settings = VentilatorSettings(
                fio2=rec.proposed_settings["fio2"],
                peep=rec.proposed_settings["peep"],
                tidal_volume_ml=rec.proposed_settings["tidal_volume_ml"],
                respiratory_rate=rec.proposed_settings["respiratory_rate"],
            )

        fixed_spo2 = [r["vitals"]["spo2"] for r in history_fixed]
        adapt_spo2 = [r["vitals"]["spo2"] for r in history_adaptive]
        fixed_dp = [r["vitals"]["driving_pressure"] for r in history_fixed]
        adapt_dp = [r["vitals"]["driving_pressure"] for r in history_adaptive]
        fixed_pplat = [r["vitals"]["plateau_pressure"] for r in history_fixed]
        adapt_pplat = [r["vitals"]["plateau_pressure"] for r in history_adaptive]

        summary = {
            "fixed_strategy": {
                "min_spo2": min(fixed_spo2),
                "mean_spo2": round(float(np.mean(fixed_spo2)), 1),
                "max_driving_pressure": max(fixed_dp),
                "mean_driving_pressure": round(float(np.mean(fixed_dp)), 1),
                "max_plateau_pressure": max(fixed_pplat),
                "hours_in_hypoxemia": sum(1 for s in fixed_spo2 if s < 88.0),
                "hours_in_high_driving_pressure": sum(1 for dp in fixed_dp if dp > 14.0),
            },
            "adaptive_strategy": {
                "min_spo2": min(adapt_spo2),
                "mean_spo2": round(float(np.mean(adapt_spo2)), 1),
                "max_driving_pressure": max(adapt_dp),
                "mean_driving_pressure": round(float(np.mean(adapt_dp)), 1),
                "max_plateau_pressure": max(adapt_pplat),
                "hours_in_hypoxemia": sum(1 for s in adapt_spo2 if s < 88.0),
                "hours_in_high_driving_pressure": sum(1 for dp in adapt_dp if dp > 14.0),
            },
        }

        return {
            "scenario": scenario,
            "total_steps": total_steps,
            "summary": summary,
            "fixed_history": history_fixed,
            "adaptive_history": history_adaptive,
        }
