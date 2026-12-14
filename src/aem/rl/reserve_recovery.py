"""A causal connected-state reserve guard for an unchanged RL dispatch policy."""
from dataclasses import dataclass, replace
from math import isfinite

from aem.config import SystemConfig
from aem.simulator import ControlAction

EPS = 1e-9


@dataclass(frozen=True)
class GuardDecision:
    command: ControlAction
    reason: str
    recovering: bool


class ReserveRecovery:
    """Protect usable reserve while connected and restore it after depletion."""

    def __init__(self, config: SystemConfig, reserve_soc: float, release_soc: float):
        if not 0 <= reserve_soc < release_soc <= 1:
            raise ValueError("Expected 0 <= reserve SOC < release SOC <= 1")
        self.config = config
        battery = config.battery
        self.reserve_soc = min(max(reserve_soc, battery.soc_min), battery.soc_max)
        self.release_soc = min(max(release_soc, battery.soc_min), battery.soc_max)
        self.recovering = False

    def decide(self, original, public):
        online = bool(public["grid_available"])
        if not online:
            self.recovering = False
            return GuardDecision(original, "island_passthrough", False)

        config, battery = self.config, self.config.battery
        soc = public["soc"]
        if self.recovering:
            self.recovering = soc < self.release_soc - EPS
        else:
            self.recovering = soc < self.reserve_soc - EPS

        dt = config.step_hours
        capacity = public["battery_capacity_kwh"]
        stored = max(public["battery_energy_kwh"] * (1 - battery.self_discharge_per_hour) ** dt,
                     battery.soc_min * capacity)
        discharge_above_reserve = max(stored - self.reserve_soc * capacity, 0.0) * battery.discharge_efficiency / dt
        protected = max(original.battery_power_kw, -discharge_above_reserve)
        reason = "reserve_protection" if protected > original.battery_power_kw + EPS else "passthrough"
        command = replace(original, battery_power_kw=protected) if reason != "passthrough" else original

        if self.recovering:
            target_kw = min(public["max_charge_kw"],
                            max(self.release_soc * capacity - stored, 0.0) / (battery.charge_efficiency * dt))
            lag_load, lag_pv = public["load_prev_kwh"], public["pv_prev_kwh"]
            # Missing lags produce no estimate and no supplemental charging command.
            if isfinite(lag_load) and isfinite(lag_pv) and min(lag_load, lag_pv) >= 0:
                lag_surplus_kw = (lag_pv * (1 - original.pv_curtailment) - lag_load) / dt
                pv_only = lag_surplus_kw > EPS or not battery.allow_grid_charging
                estimated_headroom = max(lag_surplus_kw + (0 if pv_only else config.grid.import_limit_kw), 0.0)
                desired = min(target_kw, estimated_headroom)
                base_headroom = lag_surplus_kw + (
                    config.grid.import_limit_kw if original.allow_grid_charging and battery.allow_grid_charging else 0
                )
                base_charge = min(max(original.battery_power_kw, 0.0), max(base_headroom, 0.0))
                if desired > base_charge + EPS:
                    command = replace(original, battery_power_kw=desired, allow_grid_charging=not pv_only)
                    reason = "pv_recovery" if pv_only else "grid_recovery"
        return GuardDecision(command, reason, self.recovering)
