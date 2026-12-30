"""Retrospective, passive test breaths. No recommendations or device outputs."""

from src.adaptive.airflow import solve_breath


# ICD-9-CM / ICD-10-CM prefixes suggest *what to vary* in a sensitivity test.
# They do not measure mechanics, determine severity, or establish onset time.
RESPIRATORY_SCENARIOS = {
    "COPD": ("resistance", ("4912", "492", "496"), ("J43", "J44")),
    "Asthma": ("resistance", ("493",), ("J45",)),
    "Bronchiectasis": ("resistance", ("494",), ("J47",)),
    "ARDS": ("compliance", (), ("J80",)),
    "Pneumonia": ("compliance", ("480", "481", "482", "483", "484", "485", "486", "99731"),
                  ("J12", "J13", "J14", "J15", "J16", "J17", "J18", "J95851")),
    "Pulmonary edema": ("compliance", ("5184",), ("J81",)),
    "Pulmonary fibrosis": ("compliance", ("515",), ("J8410", "J84112")),
}


def condition_axes(diagnoses: list[dict]) -> dict[str, list[str]]:
    """Keep simultaneous mechanisms. Multiple codes for one mechanism count once."""
    axes = {"resistance": [], "compliance": []}
    for name, (axis, icd9, icd10) in RESPIRATORY_SCENARIOS.items():
        for entry in diagnoses:
            code = entry["icd_code"].strip().upper().replace(".", "")
            version = entry["icd_version"]
            if (version == 9 and code.startswith(icd9)) or (version == 10 and code.startswith(icd10)):
                axes[axis].append(name)
                break
    return axes


def estimate_mechanics(event: dict) -> dict:
    """Estimate only with paired, consistent values and a passive-breath approximation."""
    tidal = event["tidal_ml"]
    cycle = 60 / event["breaths_min"]
    ti = event.get("inspiration_s")
    inputs = {
        "inspiration_s": ti if ti is not None else cycle / 3,
        "inspiration_source": "charted" if ti is not None else "assumed 1:2 timing",
        "compliance_ml": 50.0,
        "compliance_source": "assumed",
        "resistance": 8.0,
        "resistance_source": "assumed",
    }
    if not 0 < inputs["inspiration_s"] < cycle:
        raise ValueError("Invalid inspiratory time for this observation")
    plateau = event.get("plateau_pressure")
    peak = event.get("peak_pressure")
    total = event.get("total_peep")
    if (event.get("spontaneous_breaths_min") != 0 or plateau is None
            or (peak is not None and peak < plateau)):
        return inputs
    if total is not None and event.get("peep", 0) <= total < plateau:
        compliance = tidal / (plateau - total)
        if 10 <= compliance <= 120:
            inputs.update(compliance_ml=compliance, compliance_source="estimated from volume and plateau minus total PEEP")
    flow = event.get("charted_flow_l_min")
    if peak is not None and flow and event.get("flow_type") == "Fixed" and event.get("flow_shape") == "Sq.":
        resistance = (peak - plateau) / (flow / 60)
        if 1 <= resistance <= 50:
            inputs.update(resistance=resistance, resistance_source="estimated from fixed flow and peak minus plateau")
    return inputs


def simulate_observation(event: dict, diagnoses: list[dict], pattern: str, change: float) -> dict:
    """Compare like-for-like test breaths at the same input pressure or flow."""
    if not 0 <= change <= 0.5:
        raise ValueError("Sensitivity must be between 0 and 0.5")
    axes = condition_axes(diagnoses)
    inputs = estimate_mechanics(event)
    compliance = inputs["compliance_ml"]
    resistance = inputs["resistance"]
    args = (event["tidal_ml"], event["breaths_min"], inputs["inspiration_s"])
    baseline = solve_breath(*args, compliance, resistance, pattern=pattern)
    scenario = None
    if any(axes.values()) and change > 0:
        # Exercise each axis only once. This is an illustrative perturbation,
        # not a diagnosis-specific coefficient added to an observed baseline.
        test_c = compliance * (1 - change) if axes["compliance"] else compliance
        test_r = resistance * (1 + change) if axes["resistance"] else resistance
        altered = solve_breath(*args, test_c, test_r, pattern=pattern, pressure_step=baseline.pressure_step)
        scenario = {
            "compliance_ml": test_c, "resistance": test_r,
            "waveform": altered.waveform(),
        }
    return {
        "simulation_only": True,
        "pattern": pattern,
        "observation": event,
        "inputs": inputs,
        "condition_axes": axes,
        "change": change,
        "baseline": baseline.waveform(),
        "scenario": scenario,
    }
