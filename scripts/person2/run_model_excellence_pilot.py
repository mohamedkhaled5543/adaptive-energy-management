"""Run only the Stage B matched validation pilot and deterministic fallback checks."""
import argparse
from dataclasses import asdict
from datetime import date, timedelta
from functools import partial
from hashlib import file_digest
from pathlib import Path
import platform
from time import perf_counter, process_time

import numpy as np
import pandas as pd

from _common import ROOT, write_json
from audit_optimization_round2 import hourly_totals, reconcile
from evaluate_advanced_optimization import verify_physics
from aem.config import load_yaml
from aem.dataset import day_bounds_utc, load_hourly
from aem.model_excellence import CausalForecast, feasible_command, mpc_decision, reserve_rule, solve_mpc
from aem.rl.advanced_protocol import validation_environments
from aem.rl.rewards import Reward
from aem.scenarios import load_scenario
from aem.simulator import ControlAction

PLAN = ROOT / "configs/person2/model_excellence/stage_b_pilot.yaml"
INVENTORY = ROOT / "artifacts/person2/model_excellence/stage_a_2026-12-14/checkpoint_inventory.csv"
TOLERANCE = 1e-9


def hashes():
    roster = pd.read_csv(INVENTORY)
    expected_counts = {"phase2_archive": 6, "selected": 6, "round2_smoke": 4,
                       "round2_screening": 8, "round2_randomized_evening_outage": 16}
    if roster.role.value_counts().to_dict() != expected_counts or roster.path.duplicated().any():
        raise ValueError("Expected the 40 protected checkpoint identities from Stage A")
    verified = {}
    for row in roster.itertuples():
        with (ROOT / row.path).open("rb") as stream:
            digest = file_digest(stream, "sha256").hexdigest()
        if digest != row.sha256:
            raise AssertionError(f"Protected checkpoint hash changed: {row.path}")
        verified[row.path] = digest
    return verified


def make_panel(plan, days_per_block):
    if not 1 <= days_per_block <= plan["days_per_block"]:
        raise ValueError("Pilot blocks must be within the registered day count")
    eligible = set(load_scenario("base_validation").days())
    days = [(date.fromisoformat(start) + timedelta(days=offset)).isoformat()
            for start in plan["block_starts"] for offset in range(days_per_block)]
    if not set(days) <= eligible:
        raise ValueError("Stage B can only use seasonal validation dates")
    config = load_yaml(ROOT / plan["base_config"])
    return validation_environments(config, Reward.load(ROOT / plan["reward_config"]), days)


def audit_step(public, flows, config, command):
    battery = config.battery
    connected = bool(public["grid_available"])
    charge, discharge = flows["battery_charge_kwh"], flows["battery_discharge_kwh"]
    imported, exported = flows["grid_import_kwh"], flows["grid_export_kwh"]
    ac = (flows["pv_used_kwh"] + imported + discharge
          - flows["load_served_kwh"] - charge - exported)
    storage = (flows["battery_energy_before_kwh"] + charge - discharge
               - flows["battery_self_discharge_kwh"] - flows["battery_conversion_loss_kwh"]
               - flows["battery_energy_after_kwh"])
    fade = public["battery_capacity_kwh"] - flows["battery_capacity_kwh"]
    expected_fade = min(discharge * battery.fade_kwh_per_kwh_throughput,
                        max(0.0, public["battery_capacity_kwh"] - battery.retirement_capacity_kwh))
    batt_violation = (
        not -TOLERANCE <= charge <= public["max_charge_kw"] + TOLERANCE
        or not -TOLERANCE <= discharge <= public["max_discharge_kw"] + TOLERANCE
        or min(charge, discharge) > TOLERANCE
        or not battery.soc_min - TOLERANCE <= flows["soc_after"] <= battery.soc_max + TOLERANCE
        or abs(fade - expected_fade) > TOLERANCE or abs(fade - flows["battery_fade_kwh"]) > TOLERANCE
    )
    grid_violation = (
        not -TOLERANCE <= imported <= config.grid.import_limit_kw * connected + TOLERANCE
        or not -TOLERANCE <= exported <= config.grid.export_limit_kw * connected + TOLERANCE
        or min(imported, exported) > TOLERANCE
        or (not command.allow_export and exported > TOLERANCE)
        or (not command.allow_grid_charging and flows["grid_to_battery_kwh"] > TOLERANCE)
        or (not battery.allow_battery_export and flows["battery_to_grid_kwh"] > TOLERANCE)
    )
    return {"ac_residual_kwh": abs(ac), "storage_residual_kwh": abs(storage),
            "battery_violation": batt_violation, "grid_violation": grid_violation,
            "command_infeasible": not feasible_command(command, public, battery),
            "dispatch_adjusted": abs(command.battery_power_kw - flows["battery_power_applied_kw"]) > TOLERANCE}


def rollout_block(env, start, forecaster, plan, controller, solver):
    begin, cpu_start = perf_counter(), process_time()
    env.reset(options={"start": start})
    done, outage_hours = False, 0
    rows = []
    while not done:
        decision_start = perf_counter()
        public, posted = env.dispatch_observation(plan["horizon_hours"])
        outage_hours = outage_hours + 1 if not public["grid_available"] else 0
        forecast = forecaster.predict(public, posted, outage_hours)
        forecast_done = perf_counter()
        if controller == "mpc":
            command, status, solve_seconds = mpc_decision(public, forecast, env.system_config, solver)
        else:
            command, status, solve_seconds = reserve_rule(public, forecast, env.system_config), "rule", None
        decision_seconds = perf_counter() - decision_start
        _, reward, done, _, info = env.step_dispatch(command)
        flows = info["flows"]
        rows.append({**flows, **audit_step(public, flows, env.system_config, command),
                     **asdict(command), "timestamp_utc": info["timestamp_utc"], "reward": reward,
                     "solver_status": status, "solve_seconds": solve_seconds, "decision_seconds": decision_seconds,
                     "forecast_seconds": forecast_done - decision_start,
                     "forecast_pv_kwh": forecast.pv[0], "forecast_load_kwh": forecast.load[0]})
    frame = pd.DataFrame(rows)
    elapsed, cpu_seconds = perf_counter() - begin, process_time() - cpu_start
    totals = hourly_totals(frame)
    verify_physics(frame, env.system_config)
    return frame, {**totals, "wall_seconds": elapsed, "cpu_seconds": cpu_seconds}


def fault_solver(fault, public, forecast, config):
    if fault == "timeout":
        raise TimeoutError("Injected solver timeout")
    if fault == "no_solution":
        return None
    return ControlAction(1.0 + public["max_charge_kw"], allow_grid_charging=False)


def runtime_summary(traces):
    records = []
    for controller, group in traces.groupby("controller"):
        for metric in ("solve_seconds", "forecast_seconds", "decision_seconds"):
            values = group[metric].dropna() * 1000
            if values.empty:
                continue
            records.append({"controller": controller, "metric": metric, "calls": len(values),
                            "mean_ms": values.mean(), "median_ms": values.median(),
                            "p95_ms": values.quantile(0.95), "max_ms": values.max()})
    return pd.DataFrame(records)


def panel_hours(panel, *, first_block_only=False):
    hours = 0
    for env in panel:
        for start, days in env.episodes.items():
            end = (date.fromisoformat(start) + timedelta(days=days)).isoformat()
            hours += int((day_bounds_utc(end)[0] - day_bounds_utc(start)[0]) / pd.Timedelta(hours=1))
            if first_block_only:
                break
    return hours


def run(plan, output):
    forecaster = CausalForecast(load_hourly())
    solver = partial(solve_mpc, beam_width=plan["beam_width"], time_limit_seconds=plan["solve_limit_seconds"])
    primary = make_panel(plan, plan["days_per_block"])
    faults = make_panel(plan, 1)
    primary_hours = panel_hours(primary)
    fault_hours = panel_hours(faults, first_block_only=True)
    if (primary_hours > plan["max_real_solves"] or primary_hours + fault_hours > plan["max_mpc_decisions"]
            or 2 * (primary_hours + fault_hours) > plan["max_controller_hours"]):
        raise ValueError("The pilot panel exceeds the registered compute ceilings")

    runs, traces, fault_records = [], [], []
    for env in primary:
        for index, start in enumerate(env.episodes):
            pair = {}
            for controller in (("rule", "mpc") if index % 2 == 0 else ("mpc", "rule")):
                frame, metrics = rollout_block(env, start, forecaster, plan, controller, solver)
                pair[controller] = frame
                labels = {"condition": env.scenario.name, "start": start, "controller": controller}
                runs.append({**labels, **metrics})
                traces.append(frame.assign(**labels))
            shared = ["timestamp_utc", "grid_available", "load_kwh", "pv_generation_kwh",
                      "import_price_eur_per_kwh", "export_price_eur_per_kwh"]
            pd.testing.assert_frame_equal(pair["rule"][shared], pair["mpc"][shared])

    for env, fault in zip(faults, ("timeout", "no_solution", "invalid_solution")):
        start = next(iter(env.episodes))
        injected, _ = rollout_block(env, start, forecaster, plan, "mpc", partial(fault_solver, fault))
        expected, _ = rollout_block(env, start, forecaster, plan, "rule", solver)
        variable = ["solver_status", "solve_seconds", "decision_seconds", "forecast_seconds"]
        pd.testing.assert_frame_equal(injected.drop(columns=variable), expected.drop(columns=variable))
        if not injected.solver_status.eq(fault).all():
            raise AssertionError(f"Injected {fault} was not routed through fallback")
        fault_records.append(injected.assign(condition=env.scenario.name, fault=fault))

    traces = pd.concat(traces, ignore_index=True)
    injected = pd.concat(fault_records, ignore_index=True)
    runs = pd.DataFrame(runs)
    traces.to_csv(output / "hourly_pilot.csv", index=False)
    runs.to_csv(output / "episode_metrics.csv", index=False)
    injected.to_csv(output / "forced_fallback_replays.csv", index=False)
    runtime_summary(traces).to_csv(output / "runtime_summary.csv", index=False)
    mpc = traces.loc[traces.controller.eq("mpc")]
    results = {
        "controller_hours": len(traces), "real_mpc_solves": len(mpc), "forced_failure_hours": len(injected),
        "paired_fault_controller_hours": len(injected) * 2,
        "production_fallbacks": int(mpc.solver_status.ne("solved").sum()),
        "solver_status_counts": mpc.solver_status.value_counts().to_dict(),
        "invalid_optimizer_solutions": int(mpc.solver_status.eq("invalid_solution").sum()),
        "max_ac_residual_kwh": float(max(traces.ac_residual_kwh.max(), injected.ac_residual_kwh.max())),
        "max_storage_residual_kwh": float(max(traces.storage_residual_kwh.max(), injected.storage_residual_kwh.max())),
    }
    for key in ("battery_violation", "grid_violation", "command_infeasible", "dispatch_adjusted"):
        results[key] = traces.groupby("controller")[key].sum().to_dict()
        results[f"forced_{key}"] = int(injected[key].sum())
    write_json(output / "pilot_summary.json", results)
    for key in ("battery_violation", "grid_violation", "command_infeasible"):
        reconcile(sum(results[key].values()) + results[f"forced_{key}"], 0, key)
    if max(results["max_ac_residual_kwh"], results["max_storage_residual_kwh"]) > TOLERANCE:
        raise AssertionError("Physical balance residual exceeded tolerance")
    print(f"Compared {len(mpc)} matched decisions per controller and {len(injected)} forced-fallback hours.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    protected = hashes()
    plan = load_yaml(PLAN)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "manifest.json", {
        "plan": plan, "checkpoint_sha256_before": protected, "python": platform.python_version(),
        "numpy": np.__version__, "platform": platform.platform(), "processor": platform.processor(),
    })
    try:
        run(plan, output)
    finally:
        after = hashes()
        if protected != after:
            raise AssertionError("Protected checkpoints changed during the pilot")
        write_json(output / "checkpoint_sha256_after.json", after)


if __name__ == "__main__":
    main()
