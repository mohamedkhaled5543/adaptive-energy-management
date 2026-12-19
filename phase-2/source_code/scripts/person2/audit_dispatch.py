"""Audit physical dispatch independently of reward and controllers' learning code."""
import argparse
from pathlib import Path

import numpy as np

from _common import ARTIFACT_PATH, write_json
from aem.models.provenance import ORIGINS
from aem.rl.evaluation import heldout_scenarios
from aem.simulator import BALANCE_TOL_KWH, OUTAGE_CONTROL_MODES, ControlAction


def audit_scenario(scenario, seed=17, *, outage_control=None):
    rng = np.random.default_rng(seed)
    sim = scenario.make_simulator(expose_oracle=False, outage_control=outage_control)
    maxima = dict.fromkeys(("ac_balance", "dc_balance", "origin_losses", "origin_storage", "demand_sources"), 0.0)
    hours = outages = 0
    outage_served = outage_unmet = outage_discharge = 0.0
    cap = scenario.initial_capacity_fraction * sim.cfg.battery.usable_capacity_kwh
    params = sim.cfg.battery
    for block in scenario.contiguous_blocks():
        sim.reset(local_date=block[0], n_days=len(block), initial_soc=scenario.initial_soc, initial_capacity_kwh=cap)
        while not sim.done:
            flows = sim.step(ControlAction(float(rng.uniform(-5, 5)), float(rng.choice([0, 0.25])),
                                           bool(rng.integers(2)), bool(rng.integers(2)))).flows
            f = flows
            hours += 1
            err = {
                "ac_balance": f["pv_used_kwh"] + f["grid_import_kwh"] + f["battery_discharge_kwh"]
                - f["load_served_kwh"] - f["battery_charge_kwh"] - f["grid_export_kwh"],
                "dc_balance": f["battery_energy_before_kwh"] - f["battery_self_discharge_kwh"]
                + f["battery_charge_kwh"] - f["battery_discharge_kwh"] - f["battery_conversion_loss_kwh"]
                - f["battery_energy_after_kwh"],
                "origin_storage": sum(f[f"battery_{source}_stored_kwh"] for source in ORIGINS)
                - f["battery_energy_after_kwh"],
                "origin_losses": sum(f[f"battery_{source}_loss_kwh"] for source in ORIGINS)
                - f["battery_self_discharge_kwh"] - f["battery_conversion_loss_kwh"],
                "demand_sources": f["pv_to_load_kwh"] + f["grid_to_load_kwh"] + f["unmet_load_kwh"]
                + sum(f[f"battery_{source}_to_load_kwh"] for source in ORIGINS) - f["load_kwh"],
            }
            for key, residual in err.items():
                maxima[key] = max(maxima[key], abs(residual))
            if max(maxima.values()) > BALANCE_TOL_KWH:
                raise AssertionError(f"{scenario.name}: physical accounting error at hour {hours}: {err}")
            if not (params.soc_min - BALANCE_TOL_KWH <= f["soc_after"] <= params.soc_max + BALANCE_TOL_KWH
                    and 0 < f["battery_capacity_kwh"] <= cap
                    and 0 <= f["battery_charge_kwh"] <= params.max_charge_kw * sim.dt
                    and 0 <= f["battery_discharge_kwh"] <= params.max_discharge_kw * sim.dt
                    and not (f["battery_charge_kwh"] and f["battery_discharge_kwh"])
                    and not (f["grid_import_kwh"] and f["grid_export_kwh"])):
                raise AssertionError(f"{scenario.name}: invalid physical dispatch at hour {hours}")
            if not f["grid_available"]:
                if f["grid_import_kwh"] or f["grid_export_kwh"]:
                    raise AssertionError("Grid flow during outage")
                if sim.outage_control == "agent":
                    requested = f["battery_power_requested_kw"]
                    applied = f["battery_power_applied_kw"]
                    if requested * applied < 0 or abs(applied) > abs(requested) + BALANCE_TOL_KWH:
                        raise AssertionError("Islanded dispatch exceeded or reversed the battery request")
                outages += 1
                outage_served += f["load_served_kwh"]
                outage_unmet += f["unmet_load_kwh"]
                outage_discharge += f["battery_discharge_kwh"]
    report = {"scenario": scenario.name, "seed": seed, "hours": hours, "outage_hours": outages,
            "outage_served_kwh": outage_served, "outage_unmet_kwh": outage_unmet,
            "outage_battery_discharge_kwh": outage_discharge, "maximum_residual_kwh": maxima}
    if outage_control is not None:
        report["outage_control"] = sim.outage_control
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ARTIFACT_PATH)
    parser.add_argument("--all-heldout", action="store_true")
    parser.add_argument("--outage-control", choices=OUTAGE_CONTROL_MODES)
    args = parser.parse_args()
    directory = args.output / "evaluation"
    directory.mkdir(parents=True, exist_ok=True)
    audits = [audit_scenario(scenario, outage_control=args.outage_control)
              for scenario in heldout_scenarios(args.all_heldout)]
    write_json(directory / "physical_dispatch_audit.json", audits)
    print(f"Audited {sum(item['hours'] for item in audits)} hours across {len(audits)} scenarios")
