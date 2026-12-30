"""Passive two-compartment breathing for the research sandbox.

Both units share an airway opening. Each obeys R*q + v/C = pressure
above set PEEP. Volumes are in litres internally. The periodic solution
retains residual gas from previous cycles, with no leak or muscle effort.
"""

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class PassiveBreath:
    cycle_s: float
    inspiration_s: float
    compliance: tuple[float, float]
    resistance: tuple[float, float]
    tidal_l: tuple[float, float]
    residual_l: tuple[float, float]
    pressure_step: float | None

    @property
    def tau(self) -> tuple[float, float]:
        return tuple(c * r for c, r in zip(self.compliance, self.resistance))

    @property
    def auto_peep(self) -> float:
        # Static pressure after an ideal end-expiratory occlusion.
        return sum(self.residual_l) / sum(self.compliance)

    def inspiration(self, t):
        """Return volume above end expiration, inlet flow and pressure above PEEP."""
        cf, cs = self.compliance
        rf, rs = self.resistance
        vf, vs = self.residual_l
        if self.pressure_step is not None:
            p = self.pressure_step
            fast = (p * cf - vf) * -np.expm1(-t / (rf * cf))
            slow = (p * cs - vs) * -np.expm1(-t / (rs * cs))
            flow = (p - (fast + vf) / cf) / rf + (p - (slow + vs) / cs) / rs
            return fast + slow, flow, p + 0 * t

        # Under constant inlet flow the pressure difference between units relaxes
        # exponentially while total volume increases linearly.
        flow = sum(self.tidal_l) / self.inspiration_s
        equilibration = (rf + rs) * cf * cs / (cf + cs)
        steady = flow * cf / (cf + cs)
        transient = (rs * flow + vs / cs - vf / cf) / (rf + rs) - steady
        decay = np.exp(-t / equilibration)
        fast = vf + steady * t + transient * equilibration * (1 - decay)
        pressure = fast / cf + rf * (steady + transient * decay)
        return flow * t, flow + 0 * t, pressure

    def expiration(self, t):
        """Passive emptying into the PEEP boundary. Exhaled flow is negative."""
        volume = flow = 0.0
        for tau, residual, tidal in zip(self.tau, self.residual_l, self.tidal_l):
            remaining = (residual + tidal) * np.exp(-t / tau)
            volume = volume + remaining - residual
            flow = flow - remaining / tau
        return volume, flow, 0 * t

    def waveform(self) -> dict:
        """One repeatable cycle. Both sides of the valve transition are sampled."""
        ti = np.linspace(0, self.inspiration_s, 121)
        te = np.linspace(0, self.cycle_s - self.inspiration_s, 181)
        volume, flow, pressure = (
            np.concatenate(pair) for pair in zip(self.inspiration(ti), self.expiration(te))
        )
        return {
            "time_s": np.concatenate((ti, te + self.inspiration_s)).round(6).tolist(),
            "flow_l_min": (60 * flow).round(4).tolist(),
            "volume_ml": (1000 * volume).round(4).tolist(),
            "pressure_above_peep": pressure.round(4).tolist(),
            "tidal_volume_ml": round(1000 * sum(self.tidal_l), 1),
            "peak_inflow_l_min": round(float(60 * flow.max()), 1),
            "peak_outflow_l_min": round(float(60 * flow.min()), 1),
            "end_expiratory_flow_l_min": round(float(60 * flow[-1]), 2),
            "peak_pressure_above_peep": round(float(pressure.max()), 2),
            "auto_peep": round(self.auto_peep, 2),
        }


def solve_breath(
    tidal_ml: float, breaths_min: float, inspiration_s: float,
    compliance_ml: float, resistance: float, *, pattern: str = "constant",
    pressure_step: float | None = None, fast_share: float = 0.65,
    slow_multiplier: float = 3.0,
) -> PassiveBreath:
    """Solve a steady cycle analytically for a flow or pressure boundary.

    For a pressure step, fit the baseline amplitude to the observed tidal
    volume once, then reuse that amplitude for the sensitivity experiment.
    """
    values = (tidal_ml, breaths_min, inspiration_s, compliance_ml, resistance, slow_multiplier)
    if not all(math.isfinite(x) and x > 0 for x in values) or not 0 < fast_share < 1:
        raise ValueError("Invalid passive lung mechanics or breath inputs")
    if pattern not in {"constant", "pressure"}:
        raise ValueError("Unsupported inspiratory pattern")
    cycle = 60 / breaths_min
    expiration_s = cycle - inspiration_s
    if expiration_s <= 0:
        raise ValueError("Inspiration must leave time for expiration")
    vt = tidal_ml / 1000
    cf, cs = compliance_ml * fast_share / 1000, compliance_ml * (1 - fast_share) / 1000
    # Preserve the specified equivalent parallel resistance.
    rf, rs = resistance * (1 + 1 / slow_multiplier), resistance * (1 + slow_multiplier)
    taus = (rf * cf, rs * cs)
    # At steady state Vstart = (Vstart + deltaV) * exp(-Te / tau).
    kf, ks = (math.exp(-expiration_s / tau) / -math.expm1(-expiration_s / tau) for tau in taus)
    if pattern == "pressure":
        gain_f, gain_s = (
            c * -math.expm1(-inspiration_s / tau) * -math.expm1(-expiration_s / tau)
            / -math.expm1(-cycle / tau)
            for c, tau in zip((cf, cs), taus)
        )
        if pressure_step is None:
            pressure_step = vt / (gain_f + gain_s)
        if not math.isfinite(pressure_step) or pressure_step <= 0:
            raise ValueError("Invalid pressure step")
        fast, slow = pressure_step * gain_f, pressure_step * gain_s
    else:
        if pressure_step is not None:
            raise ValueError("Constant flow already determines airway pressure")
        # Integrate the fast branch flow and solve for its periodic volume
        # increment with slow increment = vt - fast.
        tau = (rf + rs) * cf * cs / (cf + cs)
        weight = tau * -math.expm1(-inspiration_s / tau) / (rf + rs)
        q = vt / inspiration_s
        steady = fast_share * q
        fast = (steady * inspiration_s + weight * (rs * q - (rf + rs) * steady + ks * vt / cs))
        fast /= 1 + weight * (kf / cf + ks / cs)
        slow = vt - fast
    return PassiveBreath(cycle, inspiration_s, (cf, cs), (rf, rs), (fast, slow),
                         (kf * fast, ks * slow), pressure_step)
