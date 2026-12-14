"""Read prior results and replay frozen policies on a small validation-only probe."""
import argparse
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from _common import ROOT, write_json
from aem.config import deep_update
from aem.rl.checkpoints import load_checkpoint
from aem.rl.environment import EnergyEnv
from aem.rl.evaluation import evaluate_policy
from aem.rl.rewards import Reward
from aem.rl.training import input_checksums
from aem.scenarios import load_scenario


def chronology():
    """Intersect chronological cutoffs with the archived seasonal groups."""
    cutoff, reserve = "2017-01-01", "2017-07-01"
    dates = {
        "training": sorted(day for day in load_scenario("base_train").days() if day < cutoff),
        "validation": sorted(day for day in load_scenario("base_validation").days() if cutoff <= day < reserve),
        "reserved_conditions": sorted(day for day in load_scenario("base_test").days() if day >= reserve),
    }
    if not max(dates["training"]) < min(dates["validation"]) <= max(dates["validation"]) < min(dates["reserved_conditions"]):
        raise AssertionError("Proposed date windows overlap")
    return dates


def summarize_logs(root):
    rows = []
    for algorithm in ("mappo", "double_dqn"):
        for seed in (17, 29, 43):
            prefix = root / "training_logs" / f"{algorithm}_seed{seed}"
            val = pd.read_csv(f"{prefix}_validation.csv")
            updates = pd.read_csv(f"{prefix}_updates.csv")
            episodes = pd.read_csv(f"{prefix}_episodes.csv").query("complete")
            dispatch = pd.read_csv(f"{prefix}_actions.csv").query(
                "grid_status == 'outage' and channel == 'battery_applied' and label == 'discharge'")
            best = val.loc[val["selection_score"].idxmax()]
            row = {
                "algorithm": algorithm, "seed": seed, "selected_step": int(best["step"]),
                "first_validation": val["selection_score"].iloc[0], "last_validation": val["selection_score"].iloc[-1],
                "best_validation": best["selection_score"],
                "training_first_window_reward_per_hour": episodes.head(50)["reward"].sum() / episodes.head(50)["hours"].sum(),
                "training_last_window_reward_per_hour": episodes.tail(50)["reward"].sum() / episodes.tail(50)["hours"].sum(),
                "training_outage_discharge_first_fraction": dispatch["fraction"].iloc[0],
                "training_outage_discharge_last_fraction": dispatch["fraction"].iloc[-1],
            }
            keys = (("battery_entropy", "grid_entropy", "value_loss", "gradient_norm") if algorithm == "mappo" else
                    ("epsilon", "replay_size", "battery_loss", "grid_loss", "battery_chosen_q_abs_mean",
                     "grid_chosen_q_abs_mean", "battery_gradient_norm", "grid_gradient_norm"))
            for key in keys:
                row[f"first_{key}"] = updates[key].iloc[0]
                row[f"last_{key}"] = updates[key].iloc[-1]
                row[f"max_{key}"] = updates[key].max()
            rows.append(row)
    return pd.DataFrame(rows)


def probe_scenarios():
    base = load_scenario("base_validation")
    return (
        replace(base, name="connected_validation_probe"),
        replace(base, name="evening_validation_probe", outage={"start_hour_local": 17, "duration_h": 4}),
        replace(base, name="midday_validation_probe", outage={"start_hour_local": 12, "duration_h": 3}),
        replace(base, name="late_aged_validation_probe", outage={"start_hour_local": 21, "duration_h": 5},
                initial_soc=0.35, initial_capacity_fraction=0.85,
                overrides=deep_update(base.overrides, {"pv": {"scale": 0.8}, "demand": {"scale": 1.15}})),
    )


def starts_for(env, permitted):
    starts = [start for start, length in env.episodes.items()
              if all((date.fromisoformat(start) + timedelta(days=i)).isoformat() in permitted
                     for i in range(length))]
    if len(starts) < 2:
        raise ValueError("Validation probe requires at least two complete blocks")
    return [starts[0], starts[-1]]


def run_probe(root, permitted):
    torch.set_num_threads(1)
    models = [("idle_reference", None, None)]
    objective = Reward.load()
    for algorithm in ("mappo", "double_dqn"):
        for seed in (17, 29, 43):
            model, metadata = load_checkpoint(root / "checkpoints" / f"{algorithm}_seed{seed}.pt")
            if metadata["config"]["outage_control"] != "agent" or Reward(**metadata["reward_config"]) != objective:
                raise ValueError("Expected the frozen agent-controlled optimization checkpoints")
            if metadata["experiment"]["input_sha256"] != input_checksums():
                raise ValueError("Frozen model input fingerprints differ from this checkout")
            models.append((algorithm, seed, model))
    results, manifest = [], []
    for scenario in probe_scenarios():
        env = EnergyEnv(scenario, objective, full_blocks=True, outage_control="agent")
        starts = starts_for(env, permitted)
        manifest.append({"scenario": scenario.name, "block_starts": starts, "overrides": scenario.overrides,
                         "outage": scenario.outage, "initial_soc": scenario.initial_soc,
                         "initial_capacity_fraction": scenario.initial_capacity_fraction})
        for algorithm, seed, model in models:
            _, summary = evaluate_policy(env, model, starts=starts, include_billing=True)
            residual = max(summary["max_balance_residual_kwh"], summary["max_source_residual_kwh"])
            if residual > 1e-9:
                raise AssertionError(f"Energy accounting residual in {scenario.name}")
            results.append({"scenario": scenario.name, "algorithm": algorithm, "seed": seed, **summary})
    return pd.DataFrame(results), manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=ROOT / "artifacts/person2/final_optimization")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    phases = chronology()
    summary = summarize_logs(args.baseline)
    probe, manifest = run_probe(args.baseline, set(phases["validation"]))
    summary.to_csv(args.output / "baseline_learning_diagnostics.csv", index=False)
    probe.to_csv(args.output / "validation_probe.csv", index=False)
    write_json(args.output / "diagnostic_protocol.json", {
        "purpose": "Frozen checkpoint diagnostic; no training or final-condition evaluation",
        "input_sha256": input_checksums(), "planned_date_partitions": phases, "probe": manifest,
    })
    print(summary[["algorithm", "seed", "first_validation", "best_validation", "last_validation"]].to_string(index=False))
    columns = ["hours", "reward_per_hour", "outage_unmet_kwh", "outage_served_fraction",
               "battery_discharge_kwh", "net_energy_cost_eur", "import_emissions_kg"]
    print(probe.groupby(["scenario", "algorithm"])[columns].mean().round(4).to_string())
    for name, days in phases.items():
        print(f"{name}: {len(days)} days, {days[0]} to {days[-1]}")
    print(f"Total validation probe rollout hours: {int(probe.hours.sum())}")


if __name__ == "__main__":
    main()
