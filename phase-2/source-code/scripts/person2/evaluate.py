"""Evaluate selected checkpoints on held-out base and stress scenarios."""
import argparse
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch

from _common import ARTIFACT_PATH, write_json
from aem.rl.checkpoints import ALGORITHMS, load_checkpoint
from aem.rl.environment import EnergyEnv
from aem.rl.evaluation import action_profile, evaluate_policy, heldout_scenarios
from aem.rl.rewards import Reward
from aem.rl.training import input_checksums, input_checksums_match
from aem.rl.xai import explain
from aem.simulator import OUTAGE_CONTROL_MODES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ARTIFACT_PATH)
    parser.add_argument("--checkpoints", type=Path, help="Separate checkpoint directory")
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 29, 43])
    parser.add_argument("--base-only", action="store_true", help="Use only the base scenario for smoke evaluation")
    parser.add_argument("--all-heldout", action="store_true", help="Use every named seasonal held-out scenario")
    parser.add_argument("--outage-control", choices=OUTAGE_CONTROL_MODES,
                        help="Override checkpoint control mode for a labeled transfer evaluation")
    parser.add_argument("--reference-auto-backup", action="store_true",
                        help="Report automatic backup separately in outage scenarios")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique")
    torch.set_num_threads(1)
    directory = args.output / "evaluation"
    xai_directory = args.output / "xai"
    if (directory / "seed_comparison.csv").exists():
        parser.error("Evaluation already exists. Choose a fresh --output and pass --checkpoints if needed.")
    directory.mkdir(parents=True, exist_ok=True)
    xai_directory.mkdir(parents=True, exist_ok=True)
    scenarios = heldout_scenarios(args.all_heldout)
    if args.base_only:
        scenarios = scenarios[:1]

    seed_rows, feature_tables, counterfactual_tables, action_records = [], [], [], []
    reward = None
    benchmark_mode = None
    modern_protocol = args.all_heldout or args.outage_control is not None or args.reference_auto_backup
    for algorithm in ALGORITHMS:
        block_tables = []
        for seed in args.seeds:
            path = (args.checkpoints or args.output / "checkpoints") / f"{algorithm}_seed{seed}.pt"
            model, metadata = load_checkpoint(path)
            if (metadata["algorithm"], metadata["seed"]) != (algorithm, seed):
                raise ValueError(f"Checkpoint identity mismatch for {path}")
            experiment = metadata.get("experiment")
            if experiment and not input_checksums_match(experiment["input_sha256"]):
                raise ValueError(f"Dataset or physical scenario configuration differs from training for {path}")
            objective = Reward(**metadata["reward_config"])
            trained_mode = metadata["config"].get("outage_control")
            mode = args.outage_control or trained_mode
            resolved = mode or ("auto_backup" if scenarios[0].system_config().grid.outage_auto_backup else "agent")
            if benchmark_mode is not None and benchmark_mode != resolved:
                raise ValueError("Checkpoints must use the same benchmark outage control mode")
            benchmark_mode = resolved
            modern_protocol = modern_protocol or trained_mode is not None
            if reward is not None and reward != objective:
                raise ValueError("Checkpoints must use the same reward objective")
            reward = objective
            for scenario in scenarios:
                decisions = []
                env = EnergyEnv(scenario, reward, full_blocks=True, outage_control=benchmark_mode)
                labels = {"algorithm": algorithm, "scenario": scenario.name, "seed": seed,
                          "checkpoint_step": metadata["step"]}
                if modern_protocol:
                    labels.update(outage_control=benchmark_mode, trained_outage_control=(
                        trained_mode or ("auto_backup" if env.system_config.grid.outage_auto_backup else "agent")))

                def capture(obs, action):
                    decisions.append((obs, action))

                def capture_dispatch(frame):
                    action_records.extend({**labels, **row} for row in action_profile(frame))

                blocks, totals = evaluate_policy(
                    env, model, on_decision=capture if scenario.name == "base_test" else None,
                    on_dispatch=capture_dispatch if modern_protocol else None, include_billing=modern_protocol)
                block_tables.append(blocks.assign(**labels))
                seed_rows.append({**labels, **totals})
                if decisions:
                    importance, counterfactuals = explain(model, decisions, algorithm=algorithm, seed=seed)
                    feature_tables.append(importance)
                    counterfactual_tables.append(counterfactuals)
                print(f"{algorithm} seed={seed} {scenario.name} hours={totals['hours']} "
                      f"reward/h={totals['reward_per_hour']:.5f}", flush=True)
        pd.concat(block_tables, ignore_index=True).to_csv(directory / f"{algorithm}_test_results.csv", index=False)

    baseline_tables, backup_rows = [], []
    for scenario in scenarios:
        env = EnergyEnv(scenario, reward, full_blocks=True, outage_control=benchmark_mode)
        blocks, totals = evaluate_policy(env, None, include_billing=modern_protocol)
        labels = {"algorithm": "idle_reference", "scenario": scenario.name, "seed": None, "checkpoint_step": None}
        if modern_protocol:
            labels.update(outage_control=benchmark_mode, trained_outage_control=None)
        baseline_tables.append(blocks.assign(**labels))
        seed_rows.append({**labels, **totals})
        if args.reference_auto_backup and scenario.outage:
            backup = EnergyEnv(scenario, reward, full_blocks=True, outage_control="auto_backup")
            _, metrics = evaluate_policy(backup, None, include_billing=True)
            backup_rows.append({"scenario": scenario.name, "outage_control": "auto_backup", **metrics})
    pd.concat(baseline_tables, ignore_index=True).to_csv(directory / "idle_reference_test_results.csv", index=False)
    pd.concat(feature_tables, ignore_index=True).to_csv(xai_directory / "feature_importance.csv", index=False)
    pd.concat(counterfactual_tables, ignore_index=True).to_csv(xai_directory / "counterfactual_examples.csv", index=False)
    protocol = {
        "metric_schema_version": 2, "seeds": args.seeds,
        "scenarios": [{"name": s.name, "initial_soc": s.initial_soc,
                       "initial_capacity_kwh": s.initial_capacity_fraction * s.system_config().battery.usable_capacity_kwh,
                       "overrides": s.overrides, "outage": s.outage} for s in scenarios],
        "reward": asdict(reward), "input_sha256": input_checksums(),
        "episode_protocol": "whole contiguous test blocks",
        "autarky_definition": "(PV direct-to-load + PV-origin battery-to-load) / total demand",
    }
    if modern_protocol:
        pd.DataFrame(action_records).to_csv(directory / "action_distributions.csv", index=False)
        protocol.update(outage_control=benchmark_mode, all_named_seasonal_tests=args.all_heldout and not args.base_only)
    if backup_rows:
        pd.DataFrame(backup_rows).to_csv(directory / "automatic_backup_reference.csv", index=False)
    write_json(directory / "evaluation_protocol.json", protocol)
    pd.DataFrame(seed_rows).to_csv(directory / "seed_comparison.csv", index=False)


if __name__ == "__main__":
    main()
