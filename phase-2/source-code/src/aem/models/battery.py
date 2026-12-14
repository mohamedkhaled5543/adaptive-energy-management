"""Battery energy storage model (AC-coupled, energy-reservoir model, hourly).

State: stored energy E [kWh], current usable capacity C [kWh], cumulative throughput.

    E(t+1) = E(t) * (1 - s) + eta_c * P_c * dt - P_d * dt / eta_d
    SOC     = E / C,   C * soc_min <= E <= C * soc_max
    0 <= P_c <= P_c_max,  0 <= P_d <= P_d_max,  P_c * P_d = 0   (never both)

P_c / P_d are AC-side powers (what the house bus sees); eta_c = eta_d = sqrt(RTE).
Degradation: C decreases linearly with AC discharge throughput, calibrated so that C
reaches eol_capacity_fraction * C0 after the warranty throughput (conservative bound).
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from aem.config import BatteryParams

EPS = 1e-9


@dataclass
class BatteryState:
    energy_kwh: float
    capacity_kwh: float
    throughput_kwh: float = 0.0          # cumulative AC discharge
    charge_throughput_kwh: float = 0.0   # cumulative AC charge
    cumulative_fade_kwh: float = 0.0


@dataclass(frozen=True)
class BatteryStepResult:
    charge_kwh: float          # AC energy into the battery during the step
    discharge_kwh: float       # AC energy out of the battery during the step
    conversion_loss_kwh: float
    self_discharge_kwh: float
    energy_before_kwh: float
    energy_after_kwh: float
    soc_before: float
    soc_after: float
    capacity_before_kwh: float
    capacity_after_kwh: float
    fade_kwh: float


class Battery:
    def __init__(self, params: BatteryParams, initial_soc: float = 0.5, capacity_kwh: float | None = None):
        self.p = params
        cap = params.usable_capacity_kwh if capacity_kwh is None else float(capacity_kwh)
        if not isfinite(cap) or cap <= 0:
            raise ValueError("capacity must be positive")
        if not params.soc_min - EPS <= initial_soc <= params.soc_max + EPS:
            raise ValueError(f"initial_soc {initial_soc} outside [{params.soc_min}, {params.soc_max}]")
        initial_soc = min(max(initial_soc, params.soc_min), params.soc_max)
        self.state = BatteryState(energy_kwh=initial_soc * cap, capacity_kwh=cap)

    # ---- derived quantities ---------------------------------------------------------
    @property
    def soc(self) -> float:
        return self.state.energy_kwh / self.state.capacity_kwh

    @property
    def retired(self) -> bool:
        return self.state.capacity_kwh <= self.p.retirement_capacity_kwh

    @property
    def usable_ac_energy_kwh(self) -> float:
        return 0.0 if self.retired else max(self.state.energy_kwh - self.e_min, 0.0) * self.p.discharge_efficiency

    @property
    def e_min(self) -> float:
        return self.p.soc_min * self.state.capacity_kwh

    @property
    def e_max(self) -> float:
        return self.p.soc_max * self.state.capacity_kwh

    def _energy_after_self_discharge(self, dt: float) -> float:
        """Self-discharge never takes the stored energy below the SOC floor (BMS reserve)."""
        e = self.state.energy_kwh
        return max(e * (1.0 - self.p.self_discharge_per_hour) ** dt, min(e, self.e_min))

    def max_charge_kw(self, dt: float = 1.0) -> float:
        """Largest feasible AC charging power for a step of length dt [h]."""
        if not isfinite(dt) or dt <= 0:
            raise ValueError("Step duration must be finite and positive")
        if self.retired:
            return 0.0
        headroom = max(self.e_max - self._energy_after_self_discharge(dt), 0.0)
        return min(self.p.max_charge_kw, headroom / (self.p.charge_efficiency * dt))

    def max_discharge_kw(self, dt: float = 1.0) -> float:
        """Largest feasible AC discharging power for a step of length dt [h]."""
        if not isfinite(dt) or dt <= 0:
            raise ValueError("Step duration must be finite and positive")
        available = max(self._energy_after_self_discharge(dt) - self.e_min, 0.0)
        fade_room = max(self.state.capacity_kwh - self.p.retirement_capacity_kwh, 0.0)
        return min(self.p.max_discharge_kw, available * self.p.discharge_efficiency / dt,
                   fade_room / self.p.fade_kwh_per_kwh_throughput / dt)

    # ---- dynamics ---------------------------------------------------------------------
    def step(self, charge_kw: float, discharge_kw: float, dt: float = 1.0) -> BatteryStepResult:
        """Apply an already-feasible (charge, discharge) pair. Raises if infeasible."""
        if not isfinite(charge_kw) or not isfinite(discharge_kw) or charge_kw < -EPS or discharge_kw < -EPS:
            raise ValueError("powers must be non-negative")
        if charge_kw > EPS and discharge_kw > EPS:
            raise ValueError("simultaneous charging and discharging is not allowed")
        max_charge, max_discharge = self.max_charge_kw(dt), self.max_discharge_kw(dt)
        if charge_kw > max_charge + EPS or discharge_kw > max_discharge + EPS:
            raise ValueError("requested power exceeds feasible limit; clip before calling step()")
        charge_kw = min(max(charge_kw, 0.0), max_charge)
        discharge_kw = min(max(discharge_kw, 0.0), max_discharge)
        if charge_kw > 0 and discharge_kw > 0:
            raise ValueError("simultaneous charging and discharging is not allowed")
        s = self.state
        e0, c0, soc0 = s.energy_kwh, s.capacity_kwh, self.soc
        e_sd = self._energy_after_self_discharge(dt)
        self_discharge = e0 - e_sd
        e_ch, e_dis = charge_kw * dt, discharge_kw * dt
        e1 = e_sd + self.p.charge_efficiency * e_ch - e_dis / self.p.discharge_efficiency
        # numerical guard only (feasibility was checked above to 1e-7 kWh)
        e1 = min(max(e1, self.e_min), self.e_max)
        retirement = self.p.retirement_capacity_kwh
        if e_dis and e_dis >= (c0 - retirement) / self.p.fade_kwh_per_kwh_throughput:
            s.capacity_kwh = retirement
            fade = c0 - retirement
        else:
            fade = e_dis * self.p.fade_kwh_per_kwh_throughput
            s.capacity_kwh = c0 - fade
        s.energy_kwh = min(e1, self.p.soc_max * s.capacity_kwh)  # stored energy cannot exceed faded max
        # conversion loss defined so that the battery's own energy balance closes exactly:
        # E_after = E_before - self_discharge + charge - discharge - loss
        loss = (e_sd + e_ch - e_dis) - s.energy_kwh
        s.throughput_kwh += e_dis
        s.charge_throughput_kwh += e_ch
        s.cumulative_fade_kwh += fade
        return BatteryStepResult(
            charge_kwh=e_ch, discharge_kwh=e_dis, conversion_loss_kwh=loss,
            self_discharge_kwh=self_discharge, energy_before_kwh=e0, energy_after_kwh=s.energy_kwh,
            soc_before=soc0, soc_after=self.soc, capacity_before_kwh=c0, capacity_after_kwh=s.capacity_kwh,
            fade_kwh=fade,
        )

    @property
    def equivalent_full_cycles(self) -> float:
        return self.state.throughput_kwh / self.p.usable_capacity_kwh
