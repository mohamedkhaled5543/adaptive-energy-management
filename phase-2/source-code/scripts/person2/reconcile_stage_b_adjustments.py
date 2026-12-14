"""Explain the saved Stage B setpoint adjustments without running any further episodes."""
import argparse
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from _common import ROOT
from benchmark_stage_c import ADJUSTMENT_CAUSES, adjustment_attribution, forecast_power
from run_model_excellence_pilot import PLAN, make_panel
from aem.config import load_yaml
from aem.models.battery import Battery
from aem.simulator import ControlAction

PILOT = ROOT / "artifacts/person2/model_excellence/stage_b_pilot_2026-12-14/hourly_pilot.csv"


def preliminary_notes(row, command, public, config):
    """Recover missing Stage B dispatch notes from raw flows and the saved command."""
    online = bool(row.grid_available)
    battery, dt = config.battery, config.step_hours
    requested = command.battery_power_kw
    charge = min(max(requested, 0.0), public["max_charge_kw"])
    discharge = min(max(-requested, 0.0), public["max_discharge_kw"])
    surplus = row.pv_available_kwh - row.load_kwh
    if not (online and command.allow_grid_charging and battery.allow_grid_charging):
        charge = min(charge, max(surplus, 0.0) / dt)
    if not (online and battery.allow_battery_export):
        discharge = min(discharge, max(-surplus, 0.0) / dt)
    notes = []
    if abs(charge - discharge - requested) > 1e-9:
        notes.append("battery_setpoint_clipped")
    net = (charge - discharge) * dt - surplus
    if charge > 0 and net > config.grid.import_limit_kw * dt * online:
        notes.append("charge_reduced_import_limit")
    if discharge > 0 and -net > config.grid.export_limit_kw * dt * online * command.allow_export:
        notes.append("discharge_reduced_export_limit")
    return notes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    plan = load_yaml(PLAN)
    plant = {env.scenario.name: env.system_config for env in make_panel(plan, plan["days_per_block"])}
    records = []
    for row in pd.read_csv(PILOT).itertuples(index=False):
        config = plant[row.condition]
        capacity = row.battery_capacity_kwh + row.battery_fade_kwh
        bms = Battery(config.battery, row.soc_before, capacity)
        bms.state.energy_kwh = row.battery_energy_before_kwh
        public = {"battery_capacity_kwh": capacity, "battery_energy_kwh": row.battery_energy_before_kwh,
                  "max_charge_kw": bms.max_charge_kw(config.step_hours),
                  "max_discharge_kw": bms.max_discharge_kw(config.step_hours), "grid_available": row.grid_available}
        command = ControlAction(row.battery_power_requested_kw, row.pv_curtailment, row.allow_grid_charging,
                                row.allow_export)
        info = adjustment_attribution(public, row._asdict(), command, config,
                                      preliminary_notes(row, command, public, config))
        forecast = SimpleNamespace(pv=[row.forecast_pv_kwh], load=[row.forecast_load_kwh])
        planned = forecast_power(public, forecast, command, config)
        records.append({"controller": row.controller, "condition": row.condition, "timestamp_utc": row.timestamp_utc,
                        "dispatch_adjusted": row.dispatch_adjusted, "grid_available": row.grid_available,
                        "planned_adjustment": abs(planned - command.battery_power_kw) > 1e-9, **info})
    analysis = pd.DataFrame(records)
    grouped = []
    for controller, frame in analysis.groupby("controller"):
        row = {"controller": controller, "hours": len(frame), "adjusted_hours": int(frame.dispatch_adjusted.sum()),
               "predicted_and_realized_adjustments": int((frame.dispatch_adjusted & frame.planned_adjustment).sum()),
               "unanticipated_realized_adjustments": int((frame.dispatch_adjusted & ~frame.planned_adjustment).sum())}
        for cause in ADJUSTMENT_CAUSES:
            row[f"{cause}_hours"] = int(frame[cause].gt(1e-9).sum())
            row[f"{cause}_sum"] = frame[cause].sum()
        grouped.append(row)
    analysis.to_csv(output / "stage_b_adjustment_reconciliation.csv", index=False)
    pd.DataFrame(grouped).to_csv(output / "stage_b_adjustment_reconciliation_summary.csv", index=False)


if __name__ == "__main__":
    main()
