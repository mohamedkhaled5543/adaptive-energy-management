"""Component-isolated policies for the development ablation."""
from dataclasses import replace

from .reserve_recovery import EPS, GuardDecision, ReserveRecovery


class ReserveOnly(ReserveRecovery):
    """Keep the connected discharge cap and omit the recovery latch and charging."""

    def decide(self, original, public):
        if not public["grid_available"]:
            return GuardDecision(original, "island_passthrough", False)
        battery = self.config.battery
        dt = self.config.step_hours
        capacity = public["battery_capacity_kwh"]
        stored = max(public["battery_energy_kwh"] * (1 - battery.self_discharge_per_hour) ** dt,
                     battery.soc_min * capacity)
        discharge_above_reserve = max(stored - self.reserve_soc * capacity, 0.0) * battery.discharge_efficiency / dt
        protected = max(original.battery_power_kw, -discharge_above_reserve)
        if protected > original.battery_power_kw + EPS:
            return GuardDecision(replace(original, battery_power_kw=protected), "reserve_protection", False)
        return GuardDecision(original, "passthrough", False)


class RecoveryOnly(ReserveRecovery):
    """Reuse the exact charging logic and latch, passing through reserve-cap decisions."""

    def decide(self, original, public):
        decision = super().decide(original, public)
        if decision.reason == "reserve_protection":
            return GuardDecision(original, "passthrough", decision.recovering)
        return decision
