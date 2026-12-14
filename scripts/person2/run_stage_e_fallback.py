"""Matched validation-only experiment for the reserve-and-recovery fallback."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from _common import ROOT, write_json
from audit_optimization_round2 import SELECTED, hourly_totals, reconcile
from benchmark_stage_c import matched_digest
from evaluate_advanced_optimization import verify_physics
from run_model_excellence_pilot import audit_step, hashes, panel_hours
from aem.config import load_yaml
from aem.rl.actions import AGENTS, decode_actions
from aem.rl.advanced_protocol import restricted, validation_environments
from aem.rl.checkpoints import load_checkpoint
from aem.rl.environment import EnergyEnv
from aem.rl.reserve_recovery import EPS, ReserveRecovery
from aem.rl.rewards import Reward
from aem.rl.training import input_checksums
from aem.scenarios import load_scenario

PLAN = ROOT / "configs/person2/model_excellence/stage_e_fallback.yaml"
STAGE_C = ROOT / "artifacts/person2/model_excellence/stage_c_benchmark_2026-12-14"


def make_panel(policy_config, reward, plan):
    dates = load_scenario("base_validation").days()
    months = plan["late_development_case"]["validation_months"]
    winter = [day for day in dates if int(day[5:7]) in months]
    settings = plan["late_development_case"]
    analogue = restricted("winter_late_development", "validation", winter, outage={
        "start_hour_local": settings["local_hour"], "duration_h": settings["duration_hours"], "every_n_days": 1,
    })
    panel = validation_environments(policy_config, reward, dates)
    panel.append(EnergyEnv(analogue, reward, full_blocks=True, outage_control="agent"))
    if any(env.scenario.split != "validation" or env.outage_control != "agent" for env in panel):
        raise ValueError("Fallback evaluation can only use agent-controlled development episodes")
    by_name = {env.scenario.name: env for env in panel}
    if (plan["reserve_soc_source"], plan["recovery_release_soc_source"]) != (
        "development_opening_soc", "connected_opening_soc"
    ):
        raise ValueError("Reserve thresholds must come from the registered development scenarios")
    thresholds = by_name["development"].scenario.initial_soc, by_name["connected"].scenario.initial_soc
    return panel, thresholds


def available_charge(public, flows, plant, command):
    """Post-decision audit using realized meter data, never passed to the fallback."""
    online = bool(public["grid_available"])
    surplus_kw = (flows["pv_generation_kwh"] * (1 - command.pv_curtailment)
                  - flows["load_kwh"]) / plant.step_hours
    grid_kw = plant.grid.import_limit_kw if online and command.allow_grid_charging and (
        plant.battery.allow_grid_charging
    ) else 0.0
    return min(public["max_charge_kw"], max(surplus_kw + grid_kw, 0.0))


def applied_without_guard(public, flows, plant, original):
    """Same-state one-hour command projection for identifying no-effect overrides."""
    request = original.battery_power_kw
    if request >= 0:
        return min(request, available_charge(public, flows, plant, original))
    deficit_kw = (flows["load_kwh"] -
                  flows["pv_generation_kwh"] * (1 - original.pv_curtailment)) / plant.step_hours
    export_kw = plant.grid.export_limit_kw if public["grid_available"] and original.allow_export and (
        plant.battery.allow_battery_export
    ) else 0.0
    return -min(-request, public["max_discharge_kw"], max(deficit_kw + export_kw, 0.0))


def episode(env, start, model, arm, thresholds, *, guard_factory=ReserveRecovery):
    obs, _ = env.reset(options={"start": start})
    guard = guard_factory(env.system_config, *thresholds) if arm == "fallback" else None
    done, rows = False, []
    while not done:
        begin = perf_counter()
        public, _ = env.dispatch_observation(0)
        actions = model.act({agent: obs[agent] for agent in AGENTS})
        original = decode_actions(actions, public)
        decision = guard.decide(original, public) if guard is not None else None
        command = decision.command if decision else original
        latency = perf_counter() - begin
        obs, reward, done, _, info = env.step_dispatch(command)
        flows = info["flows"]
        same_state = applied_without_guard(public, flows, env.system_config, original)
        intervention = command != original
        realized_grid_permission = replace(original, allow_grid_charging=True)
        opportunity = (bool(public["grid_available"]) and public["soc"] < thresholds[0] - EPS
                       and available_charge(public, flows, env.system_config, realized_grid_permission) > EPS)
        rows.append({
            **flows, **asdict(command), **audit_step(public, flows, env.system_config, command),
            "battery_capacity_before_kwh": public["battery_capacity_kwh"],
            "timestamp_utc": info["timestamp_utc"], "reward": reward, "decision_seconds": latency,
            "battery_action": actions["battery"], "grid_action": actions["grid"],
            "original_power_kw": original.battery_power_kw, "original_grid_charging": original.allow_grid_charging,
            "intervention": intervention, "reason": decision.reason if decision else "original",
            "recovering": bool(decision and decision.recovering),
            "same_state_unguarded_applied_kw": same_state,
            "no_effect_intervention": intervention and abs(same_state - flows["battery_power_applied_kw"]) <= EPS,
            "low_soc_opportunity": opportunity, "missed_opportunity": opportunity and flows["battery_charge_kwh"] <= EPS,
        })
    frame = pd.DataFrame(rows)
    if frame[["battery_violation", "grid_violation", "command_infeasible"]].to_numpy().any():
        raise AssertionError("Physical command or dispatch violation")
    fixed = ~frame.intervention
    reconcile(frame.loc[fixed, "same_state_unguarded_applied_kw"], frame.loc[fixed, "battery_power_applied_kw"],
              "same-state power audit on unchanged commands")
    out = frame.grid_available.eq(0)
    totals = hourly_totals(frame)
    totals.update(
        matched_digest=matched_digest(frame), max_physical_residual=verify_physics(frame, env.system_config),
        outage_load_kwh=float(frame.loc[out, "load_kwh"].sum()), outage_served_kwh=float(frame.loc[out, "load_served_kwh"].sum()),
        battery_charge_kwh=float(frame.battery_charge_kwh.sum()),
        battery_throughput_kwh=float(frame.battery_charge_kwh.sum() + frame.battery_discharge_kwh.sum()),
        mean_outage_soc=frame.loc[out, "soc_before"].mean(), sum_outage_soc=frame.loc[out, "soc_before"].sum(),
        sum_decision_seconds=frame.decision_seconds.sum(), matched_final_soc=frame.soc_after.iloc[-1],
    )
    for name in ("intervention", "no_effect_intervention", "low_soc_opportunity", "missed_opportunity", "dispatch_adjusted"):
        totals[name] = int(frame[name].sum())
    return frame, totals


def run_policy(job):
    algorithm, seed, policy_config, plan, thresholds, output = job
    torch.set_num_threads(1)
    reward = Reward.load()
    model, meta = load_checkpoint(SELECTED / "checkpoints" / f"{algorithm}_seed{seed}.pt")
    if ((meta["algorithm"], meta["seed"]) != (algorithm, seed) or meta["reward_config"] != asdict(reward)
            or meta["experiment"]["input_sha256"] != input_checksums()):
        raise ValueError("Selected checkpoint identity or input provenance mismatch")
    panel, _ = make_panel(policy_config, reward, plan)
    frames, records = [], []
    for env in panel:
        for block_index, start in enumerate(env.episodes):
            match = []
            arms = ("original", "fallback") if block_index % 2 == 0 else ("fallback", "original")
            for arm in arms:
                frame, metrics = episode(env, start, model, arm, thresholds)
                labels = {"algorithm": algorithm, "seed": seed, "condition": env.scenario.name,
                          "block": start, "arm": arm}
                records.append({**labels, **metrics})
                frames.append(frame.assign(**labels))
                match.append(metrics["matched_digest"])
            if match[0] != match[1]:
                raise AssertionError("Paired policies saw different exogenous trajectories or opening state")
    pd.concat(frames, ignore_index=True).to_csv(output / "hourly" / f"{algorithm}_seed{seed}.csv.gz", index=False)
    print(f"{algorithm} seed {seed}: {sum(row['hours'] for row in records):,} controller-hours", flush=True)
    return records


def verify_stage_c(blocks, baseline):
    key = ["algorithm", "seed", "condition", "block"]
    old = baseline.loc[baseline.seed.notna()].rename(columns={"family": "algorithm"}).set_index(key).sort_index()
    original = blocks.loc[blocks.arm.eq("original") & blocks.condition.ne("winter_late_development")]
    original = original.set_index(key).sort_index()
    if not old.index.equals(original.index) or not old.matched_digest.equals(original.matched_digest):
        raise AssertionError("Original replay differs from Stage C in scope or physical inputs")
    columns = ["net_energy_cost_eur", "outage_unmet_kwh", "battery_fade_kwh", "reward_per_hour"]
    reconcile(original[columns], old[columns], "original policy agreement with Stage C")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=4)
    args = parser.parse_args()
    from summarize_stage_e_fallback import summarize

    started = perf_counter()
    before = hashes()
    plan = load_yaml(PLAN)
    stage_c = load_yaml(ROOT / plan["stage_c_plan"])
    pilot = load_yaml(ROOT / stage_c["pilot_config"])
    policy_config = load_yaml(ROOT / pilot["base_config"])
    stage_c_frozen = json.loads((STAGE_C / "manifest.json").read_text(encoding="utf-8"))
    if (stage_c_frozen["data_sha256"] != input_checksums() or stage_c_frozen["protected_sha256_before"] != before
            or stage_c_frozen["validation_days"] != load_scenario("base_validation").days()):
        raise ValueError("Stage C data, validation dates or policy hashes changed")
    panel, thresholds = make_panel(policy_config, Reward.load(), plan)
    output = args.output.resolve()
    (output / "hourly").mkdir(parents=True, exist_ok=False)
    roster = [(algorithm, seed) for algorithm in ("mappo", "double_dqn") for seed in stage_c["retained_seeds"]]
    budget = panel_hours(panel) * len(roster) * 2
    reward_path = ROOT / pilot["reward_config"]
    reward_hash = sha256(reward_path.read_bytes()).hexdigest()
    write_json(output / "manifest.json", {
        "plan": plan, "reserve_soc": thresholds[0], "recovery_release_soc": thresholds[1],
        "roster": roster, "validation_only": True, "controller_hour_budget": budget,
        "reward_sha256": reward_hash, "protected_sha256_before": before, "workers": args.jobs,
        "episode_panel": {env.scenario.name: list(env.episodes.items()) for env in panel},
        "training_transitions": 0, "reserved_rollout_hours": 0,
    })
    try:
        jobs = [(*item, policy_config, plan, thresholds, output) for item in roster]
        rows = []
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for completed in as_completed([pool.submit(run_policy, job) for job in jobs]):
                rows.extend(completed.result())
        blocks = pd.DataFrame(rows).sort_values(["algorithm", "seed", "condition", "block", "arm"])
        reconcile(blocks.hours.sum(), budget, "completed controller-hours")
        verify_stage_c(blocks, pd.read_csv(STAGE_C / "episode_metrics.csv"))
        blocks.to_csv(output / "episode_metrics.csv", index=False)
        summarize(blocks, output, plan)
        write_json(output / "completed.json", {
            "controller_hours": int(blocks.hours.sum()), "wall_seconds": perf_counter() - started,
            "maximum_physical_residual_kwh": float(blocks.max_physical_residual.max()),
            "protected_checkpoint_count": len(before), "training_transitions": 0, "reserved_rollout_hours": 0,
        })
    finally:
        after = hashes()
        if before != after or reward_hash != sha256(reward_path.read_bytes()).hexdigest():
            raise AssertionError("Protected checkpoint or reward identity changed")
        write_json(output / "checkpoint_sha256_after.json", after)


if __name__ == "__main__":
    main()
