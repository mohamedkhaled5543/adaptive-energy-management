"""Proportional battery inventory ledger. All external flows use the AC boundary."""
from aem.models.battery import BatteryStepResult

ORIGINS = ("pv", "grid", "unknown")
TOL_KWH = 1e-9


class BatteryProvenance:
    def __init__(self, initial_energy_kwh: float):
        self.stored = {"pv": 0.0, "grid": 0.0, "unknown": initial_energy_kwh}

    def account(self, result: BatteryStepResult, *, pv_charge_kwh: float, grid_charge_kwh: float,
                discharge_to_load_kwh: float, charge_efficiency: float, discharge_efficiency: float):
        """Remove storage losses and withdrawals from a perfectly mixed DC inventory."""
        before = sum(self.stored.values())
        if abs(before - result.energy_before_kwh) > TOL_KWH:
            raise AssertionError("Battery origin inventory does not match initial stored energy")
        if abs(pv_charge_kwh + grid_charge_kwh - result.charge_kwh) > TOL_KWH:
            raise AssertionError("Battery charge origins do not reconcile")
        charge = {"pv": pv_charge_kwh, "grid": grid_charge_kwh, "unknown": 0.0}
        withdrawn = result.discharge_kwh / discharge_efficiency
        removal = result.self_discharge_kwh + withdrawn
        remainder = {
            source: max(0.0, amount - (removal * amount / before if before else 0.0))
            + charge[source] * charge_efficiency
            for source, amount in self.stored.items()
        }
        total = sum(remainder.values())
        if total < result.energy_after_kwh - TOL_KWH:
            raise AssertionError("Provenance cannot account for an increase in stored energy")
        # If the reduced capacity limits energy, spill the same fraction of each remaining origin.
        retained = result.energy_after_kwh / total if total else 0.0
        flows = {}
        for source in ORIGINS:
            amount = self.stored[source]
            share = amount / before if before else 0.0
            discharge = result.discharge_kwh * share
            to_load = discharge_to_load_kwh * share
            remaining = remainder[source] * retained
            flows[f"battery_{source}_discharge_kwh"] = discharge
            flows[f"battery_{source}_to_load_kwh"] = to_load
            flows[f"battery_{source}_to_grid_kwh"] = discharge - to_load
            flows[f"battery_{source}_stored_kwh"] = remaining
            flows[f"battery_{source}_loss_kwh"] = (
                result.self_discharge_kwh * share + (withdrawn - result.discharge_kwh) * share
                + charge[source] * (1.0 - charge_efficiency) + max(0.0, remainder[source] - remaining)
            )
            self.stored[source] = remaining
        if abs(sum(self.stored.values()) - result.energy_after_kwh) > TOL_KWH:
            raise AssertionError("Battery origin inventory does not match final stored energy")
        return flows
