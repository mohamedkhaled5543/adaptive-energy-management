"""Run the matched Stage C validation benchmark; keep reserved episodes closed."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from functools import partial
from hashlib import sha256
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import pandas as pd
import torch

from _common import ROOT, write_json
from audit_optimization_round2 import SELECTED, hourly_totals, reconcile
from evaluate_advanced_optimization import verify_physics
from run_model_excellence_pilot import audit_step, hashes, panel_hours
from aem.config import load_yaml
from aem.dataset import load_hourly
from aem.model_excellence import CausalForecast, forecast_dispatch, mpc_decision, reserve_rule, solve_mpc
from aem.reference_dispatch import idle_policy
from aem.rl.actions import AGENTS, decode_actions
from aem.rl.advanced_protocol import validation_environments
from aem.rl.checkpoints import load_checkpoint
from aem.rl.rewards import Reward
from aem.rl.training import input_checksums
from aem.scenarios import load_scenario

PLAN = ROOT / "configs/person2/model_excellence/stage_c_benchmark.yaml"
EPS = 1e-9
ADJUSTMENT_CAUSES = (
    "equipment_limit_kw", "soc_limit_kw", "retirement_limit_kw", "pv_only_charging_kw",
    "battery_export_prohibited_kw", "island_source_sink_kw", "grid_import_limit_kw",
    "grid_export_limit_kw", "export_permission_kw", "other_intervention_kw",
)
MATCH_COLUMNS = (
    "timestamp_utc", "grid_available", "load_kwh", "pv_generation_kwh", "import_price_eur_per_kwh",
    "export_price_eur_per_kwh", "carbon_intensity_kg_per_kwh",
)


def adjustment_attribution(public, flows, command, config, notes):
    """Reconcile sequential reductions against applied power after dispatch, not at decision time."""
    battery = config.battery
    available = bool(public["grid_available"])
    requested = command.battery_power_kw
    charging = requested >= 0
    rated = battery.max_charge_kw if charging else battery.max_discharge_kw
    capacity, energy = public["battery_capacity_kwh"], public["battery_energy_kwh"]
    floor, ceiling = capacity * battery.soc_min, capacity * battery.soc_max
    stored = max(energy * (1 - battery.self_discharge_per_hour) ** config.step_hours, floor)
    dt = config.step_hours
    room = ((ceiling - stored) / battery.charge_efficiency if charging
            else (stored - floor) * battery.discharge_efficiency) / dt
    certified = public["max_charge_kw"] if charging else public["max_discharge_kw"]
    by_rating = min(abs(requested), rated)
    by_soc = min(by_rating, max(room, 0))
    by_bms = min(by_soc, certified)
    parts = dict.fromkeys(ADJUSTMENT_CAUSES, 0.0)
    parts["equipment_limit_kw"] = abs(requested) - by_rating
    parts["soc_limit_kw"] = by_rating - by_soc
    parts["retirement_limit_kw"] = by_soc - by_bms
    local = (flows["pv_available_kwh"] - flows["load_kwh"]) / dt
    by_local = by_bms
    if charging and not (available and command.allow_grid_charging and battery.allow_grid_charging):
        by_local = min(by_bms, max(local, 0))
        key = "pv_only_charging_kw" if available else "island_source_sink_kw"
        parts[key] = by_bms - by_local
    elif not charging and not (available and battery.allow_battery_export):
        by_local = min(by_bms, max(-local, 0))
        key = "battery_export_prohibited_kw" if available else "island_source_sink_kw"
        parts[key] = by_bms - by_local
    applied = flows["battery_power_applied_kw"]
    network = max(by_local - abs(applied), 0.0)
    if "charge_reduced_import_limit" in notes:
        key = "grid_import_limit_kw" if available else "island_source_sink_kw"
    elif "discharge_reduced_export_limit" in notes:
        key = ("island_source_sink_kw" if not available else
               "grid_export_limit_kw" if command.allow_export else "export_permission_kw")
    else:
        key = "other_intervention_kw"
    parts[key] += network
    reconcile(sum(parts.values()), abs(requested - applied), "setpoint adjustment attribution")
    return {**parts, "simulator_battery_clip": "battery_setpoint_clipped" in notes,
            "outage_auto_backup": "outage_auto_backup" in notes, "simulator_notes": "|".join(notes)}


def forecast_power(public, forecast, command, config):
    battery = np.array([public["battery_energy_kwh"]])
    capacity = np.array([public["battery_capacity_kwh"]])
    _, _, imported, exported, unmet, curtailed, discharged = forecast_dispatch(
        battery, capacity, np.array([command.battery_power_kw]), np.array([command.allow_grid_charging]),
        forecast.pv[0], forecast.load[0], bool(public["grid_available"]), config)
    return float((forecast.pv[0] + imported[0] - exported[0] - curtailed[0] - forecast.load[0] + unmet[0])
                 / config.step_hours)


def matched_digest(frame):
    """Fingerprint the full exogenous trajectory plus opening battery state."""
    opener = frame.iloc[0][["soc_before", "battery_capacity_before_kwh", "battery_energy_before_kwh"]]
    return sha256((frame[list(MATCH_COLUMNS)].to_csv(index=False) + opener.to_csv()).encode()).hexdigest()


def play(env, start, policy, forecaster, pilot, solver):
    observation, _ = env.reset(options={"start": start})
    done, outage_hours = False, 0
    rows = []
    begin, cpu = perf_counter(), process_time()
    while not done:
        started = perf_counter()
        classical = forecaster is not None
        public, prices = env.dispatch_observation(pilot["horizon_hours"] if classical else 0)
        outage_hours = outage_hours + 1 if not public["grid_available"] else 0
        solve_seconds = None
        status, actions = "", {}
        if classical:
            forecast = forecaster.predict(public, prices, outage_hours)
            if solver is not None:
                command, status, solve_seconds = mpc_decision(public, forecast, env.system_config, solver)
            else:
                command = reserve_rule(public, forecast, env.system_config)
        elif policy is None:
            command = idle_policy(None, public)
            if not public["grid_available"]:
                # The idle reference requests zero power. These equivalent permissions match the
                # other controllers; the plant already masks both when disconnected.
                command = replace(command, allow_grid_charging=False, allow_export=False)
            else:
                command = replace(command, allow_grid_charging=env.system_config.battery.allow_grid_charging)
        else:
            actions = policy.act({agent: observation[agent] for agent in AGENTS})
            command = decode_actions(actions, public)
        decision = perf_counter() - started
        observation, reward, done, _, info = env.step_dispatch(command)
        flows = info["flows"]
        predicted_kw = forecast_power(public, forecast, command, env.system_config) if classical else None
        rows.append({
            **flows, **audit_step(public, flows, env.system_config, command),
            **adjustment_attribution(public, flows, command, env.system_config, info["notes"]),
            **asdict(command), "timestamp_utc": info["timestamp_utc"], "reward": reward,
            "battery_capacity_before_kwh": public["battery_capacity_kwh"], "battery_action": actions.get("battery"),
            "grid_action": actions.get("grid"), "decision_seconds": decision, "solver_status": status,
            "solve_seconds": solve_seconds, "forecast_applied_kw": predicted_kw,
        })
    wall_seconds, cpu_seconds = perf_counter() - begin, process_time() - cpu
    frame = pd.DataFrame(rows)
    totals = hourly_totals(frame)
    residual = verify_physics(frame, env.system_config)
    if frame[["battery_violation", "grid_violation", "command_infeasible"]].to_numpy().any():
        raise AssertionError("Pilot safety audit rejected a command or realized flow")
    out = frame.grid_available.eq(0)
    totals.update(
        wall_seconds=wall_seconds, cpu_seconds=cpu_seconds, ac_residual_kwh=frame.ac_residual_kwh.max(),
        max_physical_residual_kwh=residual, matched_digest=matched_digest(frame),
        outage_load_kwh=frame.loc[out, "load_kwh"].sum(), outage_served_kwh=frame.loc[out, "load_served_kwh"].sum(),
        outage_fade_kwh=frame.loc[out, "battery_fade_kwh"].sum(),
        connected_fade_kwh=frame.loc[~out, "battery_fade_kwh"].sum(),
        outage_discharge_kwh=frame.loc[out, "battery_discharge_kwh"].sum(),
        connected_discharge_kwh=frame.loc[~out, "battery_discharge_kwh"].sum(),
        pv_generation_kwh=frame.pv_generation_kwh.sum(), pv_used_kwh=frame.pv_used_kwh.sum(),
        degradation_cost_eur=frame.degradation_cost_eur.sum(),
        pv_curtailed_kwh=frame.pv_curtailed_kwh.sum(),
        pv_load_supply_kwh=(frame.pv_to_load_kwh + frame.battery_pv_to_load_kwh).sum(),
        load_kwh=frame.load_kwh.sum(), sum_decision_seconds=frame.decision_seconds.sum(),
        adjusted_hours=int(frame.dispatch_adjusted.sum()),
    )
    return frame, totals


def run_policy(job):
    name, family, seed, wear, pilot, panel_config, dates, output = job
    torch.set_num_threads(1)
    reward = Reward.load(ROOT / pilot["reward_config"])
    model = None
    if seed is not None:
        path = SELECTED / "checkpoints" / f"{family}_seed{seed}.pt"
        model, metadata = load_checkpoint(path)
        if ((metadata["algorithm"], metadata["seed"]) != (family, seed)
                or metadata["reward_config"] != asdict(reward)
                or metadata["experiment"]["input_sha256"] != input_checksums()):
            raise ValueError(f"Selected checkpoint metadata differs from the benchmark: {path}")
    forecaster = CausalForecast(load_hourly()) if family in ("rule", "mpc", "mpc_wear") else None
    solver = (partial(solve_mpc, beam_width=pilot["beam_width"], time_limit_seconds=pilot["solve_limit_seconds"],
                      wear_multiplier=wear) if wear is not None else None)
    totals, frames = [], []
    for env in validation_environments(panel_config, reward, dates):
        for start in env.episodes:
            frame, summary = play(env, start, model, forecaster, pilot, solver)
            labels = {"condition": env.scenario.name, "block": start, "controller": name, "family": family}
            totals.append({**labels, "seed": seed, **summary})
            frames.append(frame.assign(**labels))
    pd.concat(frames, ignore_index=True).to_csv(output / "hourly" / f"{name}.csv.gz", index=False)
    print(f"{name}: {sum(row['hours'] for row in totals):,} validation hours", flush=True)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=4)
    args = parser.parse_args()
    from summarize_stage_c import summarize

    started = perf_counter()
    before = hashes()
    config = load_yaml(PLAN)
    pilot = load_yaml(ROOT / config["pilot_config"])
    if config["validation_split"] != "base_validation":
        raise ValueError("Stage C only supports the registered validation split")
    dates = load_scenario("base_validation").days()
    plant = load_yaml(ROOT / pilot["base_config"])
    panel = validation_environments(plant, Reward.load(ROOT / pilot["reward_config"]), dates)
    if [env.scenario.name for env in panel] != config["conditions"] or any(
        env.outage_control != "agent" or env.scenario.split != "validation" for env in panel
    ):
        raise ValueError("Stage C requires the three unchanged development conditions and agent dispatch")
    roster = [(name, name, None, None) for name in ("idle", "rule")]
    roster += [("mpc", "mpc", None, 1.0)]
    roster += [(f"mpc_wear{x:g}", "mpc_wear", None, x) for x in config["mpc_diagnostic_wear_multipliers"]]
    roster += [(f"{algorithm}_seed{seed}", algorithm, seed, None)
               for algorithm in ("mappo", "double_dqn") for seed in config["retained_seeds"]]
    hours = panel_hours(panel)
    planned = hours * len(roster)
    if planned > config["max_controller_hours"]:
        raise ValueError("Stage C hour allocation exceeds the approved ceiling")
    output = args.output.resolve()
    (output / "hourly").mkdir(parents=True, exist_ok=False)
    write_json(output / "manifest.json", {
        "plan": config, "pilot_settings": pilot, "workers": args.jobs, "roster": roster, "validation_days": dates,
        "scenario_settings": [
            {"name": env.scenario.name, "opening_soc": env.scenario.initial_soc,
             "capacity_fraction": env.scenario.initial_capacity_fraction, "outage": env.scenario.outage,
             "overrides": env.scenario.overrides} for env in panel],
        "protected_sha256_before": before, "data_sha256": input_checksums(), "hours_per_policy": hours,
        "planned_controller_hours": planned, "training_transitions": 0, "reserved_rollout_hours": 0,
    })
    try:
        jobs = [(*item, pilot, plant, dates, output) for item in roster]
        records = []
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            for completed in as_completed([executor.submit(run_policy, job) for job in jobs]):
                records.extend(completed.result())
        blocks = pd.DataFrame(records).sort_values(["controller", "condition", "block"])
        matched = blocks.pivot(index=["condition", "block"], columns="controller", values="matched_digest")
        if len(matched) != sum(len(env.episodes) for env in panel) or not matched.nunique(axis=1).eq(1).all():
            raise AssertionError("Exogenous trajectories or initial states differed across the controller roster")
        reconcile(blocks.hours.sum(), planned, "evaluation budget")
        blocks.to_csv(output / "episode_metrics.csv", index=False)
        summarize(blocks, output, config)
        write_json(output / "completed.json", {"controller_hours": int(blocks.hours.sum()),
                                               "unique_calendar_blocks": int(blocks.block.nunique()),
                                               "wall_seconds": perf_counter() - started,
                                               "summed_worker_trajectory_cpu_seconds": float(blocks.cpu_seconds.sum()),
                                               "max_physical_residual_kwh": float(blocks.max_physical_residual_kwh.max())})
    finally:
        after = hashes()
        if before != after:
            raise AssertionError("Protected checkpoint hashes changed")
        write_json(output / "protected_sha256_after.json", after)


if __name__ == "__main__":
    main()
