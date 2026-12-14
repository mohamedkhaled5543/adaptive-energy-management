"""Aggregate full-split KPIs across training seeds."""
import argparse
import json
from pathlib import Path

import pandas as pd

from _common import ARTIFACT_PATH, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ARTIFACT_PATH)
    parser.add_argument("--training-output", type=Path, help="Read training logs from another run directory")
    parser.add_argument("--prior-output", type=Path,
                        help="Compare with previous policies replayed under the identical benchmark protocol")
    args = parser.parse_args()
    directory = args.output / "evaluation"
    seeds = pd.read_csv(directory / "seed_comparison.csv")
    keys = ["scenario", "algorithm"]
    metrics = seeds.select_dtypes(include="number").columns.difference(["seed", "checkpoint_step"], sort=False)
    groups = seeds.groupby(keys)
    averages = groups[list(metrics)].mean().add_suffix("_mean")
    deviation = groups[list(metrics)].std().add_suffix("_sd")
    metrics_frame = pd.concat([groups.size().rename("runs"), averages, deviation], axis=1)
    comparison = pd.concat([metrics_frame.index.to_frame(index=False),
                            metrics_frame.reset_index(drop=True)], axis=1)
    comparison.to_csv(directory / "algorithm_comparison.csv", index=False)
    paired_metrics = ["cumulative_reward", "reward_per_hour", "net_energy_cost_eur", "import_emissions_kg",
                      "unmet_load_kwh", "energy_autarky", "pv_utilization_ratio", "battery_discharge_kwh"]
    learned = seeds[seeds["seed"].notna()].set_index(["scenario", "seed", "algorithm"])
    paired = learned.xs("double_dqn", level="algorithm")[paired_metrics].sort_index()
    mappo = learned.xs("mappo", level="algorithm")[paired_metrics].sort_index()
    if not paired.index.equals(mappo.index):
        raise ValueError("Algorithm comparison requires matching scenario and seed pairs")
    paired = paired - mappo
    paired.to_csv(directory / "paired_seed_differences.csv")
    paired_stats = paired.groupby("scenario").agg(["mean", "std"])
    paired_stats.columns = [f"{metric}_{'sd' if statistic == 'std' else statistic}"
                            for metric, statistic in paired_stats.columns]
    paired_stats.to_csv(directory / "paired_seed_summary.csv")
    baseline = seeds[seeds.algorithm == "idle_reference"].set_index("scenario")[list(metrics)]
    learned_totals = seeds[seeds.seed.notna()].set_index(["scenario", "algorithm", "seed"])[list(metrics)]
    versus_idle = learned_totals.sub(baseline, axis=0, level="scenario")
    versus_idle.to_csv(directory / "seed_differences_vs_idle.csv")
    idle_summary = versus_idle.groupby(["scenario", "algorithm"]).agg(["mean", "std"])
    idle_summary.columns = [f"{metric}_{'sd' if statistic == 'std' else statistic}"
                            for metric, statistic in idle_summary.columns]
    idle_summary.to_csv(directory / "comparison_vs_idle.csv")
    protocol = json.loads((directory / "evaluation_protocol.json").read_text(encoding="utf-8"))
    previous_performance = None
    if args.prior_output:
        prior = args.prior_output / "evaluation"
        prior_protocol = json.loads((prior / "evaluation_protocol.json").read_text(encoding="utf-8"))
        fair_keys = ("input_sha256", "outage_control", "scenarios", "seeds", "reward", "episode_protocol")
        if any(prior_protocol[key] != protocol[key] for key in fair_keys):
            raise ValueError("Previous-policy comparison requires identical evaluation inputs and control mode")
        prior_seeds = pd.read_csv(prior / "seed_comparison.csv")
        prior_totals = prior_seeds[prior_seeds.seed.notna()].set_index(list(learned_totals.index.names))
        if not prior_totals.index.sort_values().equals(learned_totals.index.sort_values()):
            raise ValueError("Previous-policy comparison requires matched scenario, algorithm and seed")
        common = learned_totals.columns.intersection(prior_totals.columns, sort=False)
        changes = learned_totals[common] - prior_totals[common]
        changes.to_csv(directory / "paired_vs_previous_policies.csv")
        grouped_changes = changes.groupby(["scenario", "algorithm"]).agg(["mean", "std"])
        grouped_changes.columns = [f"{metric}_{'sd' if statistic == 'std' else statistic}"
                                   for metric, statistic in grouped_changes.columns]
        grouped_changes.to_csv(directory / "comparison_vs_previous_policies.csv")
        previous_performance = json.loads(grouped_changes.reset_index().to_json(orient="records"))
    training = []
    for algorithm in ("mappo", "double_dqn"):
        log_dir = (args.training_output or args.output) / "training_logs"
        runs = pd.read_csv(log_dir / f"{algorithm}_runs.csv")
        for index, seed in runs["seed"].items():
            series = pd.read_csv(log_dir / f"{algorithm}_seed{seed}_validation.csv")["selection_score"]
            runs.loc[index, "validation_first_reward_per_hour"] = series.iloc[0]
            runs.loc[index, "validation_final_reward_per_hour"] = series.iloc[-1]
            runs.loc[index, "validation_improvement"] = series.iloc[-1] - series.iloc[0]
            if len(series) > 1:
                runs.loc[index, "validation_final_interval_change"] = series.iloc[-1] - series.iloc[-2]
        learning_metrics = (
            "runtime_seconds", "mean_cumulative_reward", "mean_episode_hours", "validation_score",
            "validation_first_reward_per_hour", "validation_final_reward_per_hour",
            "validation_improvement", "validation_final_interval_change",
        )
        for metric in learning_metrics:
            if metric not in runs:
                continue
            training.append({"algorithm": algorithm, "metric": metric, "mean": runs[metric].mean(),
                             "sample_sd": runs[metric].std()})
    summary = {
        "protocol": protocol, "energy_performance": json.loads(comparison.to_json(orient="records")),
        "learning_performance": json.loads(pd.DataFrame(training).to_json(orient="records")),
        "pairing": "Independent Double DQN minus MAPPO, paired by scenario and training seed",
        "paired_performance": json.loads(paired_stats.reset_index().to_json(orient="records")),
    }
    if previous_performance is not None:
        summary["previous_pairing"] = "Current minus previous policy, matched by scenario, algorithm and seed"
        summary["previous_policy_comparison"] = previous_performance
    write_json(directory / "evaluation_summary.json", summary)


if __name__ == "__main__":
    main()
