"""Generate figures from the recorded training, evaluation, and explanation tables."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import ARTIFACT_PATH

NAMES = {"mappo": "MAPPO", "double_dqn": "Independent Double DQN", "idle_reference": "Idle reference"}
COLORS = {"mappo": "#18796b", "double_dqn": "#325fb3", "idle_reference": "#6e7781"}


def save(fig, directory, name):
    fig.savefig(directory / f"{name}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def learning(directory, output, algorithm):
    table = pd.read_csv(directory / f"{algorithm}_training.csv")
    table = table[table["complete"]]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    for seed, rows in table.groupby("seed"):
        axes[0].plot(rows["step"], rows["reward_moving_avg"], label=f"Seed {seed}")
        axes[1].plot(rows["step"], rows["reward_per_hour_moving_avg"])
    axes[0].set(title=f"{NAMES[algorithm]} learning curve", ylabel="Episode reward")
    axes[1].set(xlabel="Training transitions", ylabel="Reward per hour")
    axes[0].legend()
    save(fig, output, f"{algorithm}_learning_curve")


def stability(directory, output):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for algorithm in ("mappo", "double_dqn"):
        files = sorted(directory.glob(f"{algorithm}_seed*_validation.csv"))
        records = pd.concat([pd.read_csv(path) for path in files], ignore_index=True)
        groups = records.groupby("step")["selection_score"]
        mean, sd = groups.mean(), groups.std().fillna(0.0)
        ax.plot(mean.index, mean, label=NAMES[algorithm], marker="o", color=COLORS[algorithm])
        ax.fill_between(mean.index, mean - sd, mean + sd, alpha=0.17, color=COLORS[algorithm])
    ax.set(title="Validation reward stability across seeds", xlabel="Training transitions",
           ylabel="Validation reward per hour")
    ax.legend()
    save(fig, output, "training_stability")


def comparisons(table, directory):
    scenarios = ("base_test", "outage_stress_test")
    labels = ("Base test", "Synthetic outage test")
    metrics = {
        "reward_comparison": ("reward_per_hour", "Shared reward per hour"),
        "operational_cost_comparison": ("net_energy_cost_eur", "Net operational cost (EUR)"),
        "emissions_comparison": ("import_emissions_kg", "Import emissions (kg CO₂)"),
        "reliability_comparison": ("unmet_load_kwh", "Unmet demand (kWh)"),
        "battery_degradation_comparison": ("battery_fade_kwh", "Usable capacity loss (kWh)"),
    }
    for filename, (metric, label) in metrics.items():
        fig, ax = plt.subplots(figsize=(8, 4.1))
        x = np.arange(len(scenarios))
        for index, algorithm in enumerate(NAMES):
            rows = table[table["algorithm"] == algorithm].set_index("scenario").loc[list(scenarios)]
            ax.bar(x + (index - 1) * 0.25, rows[f"{metric}_mean"], width=0.24, label=NAMES[algorithm],
                   yerr=rows[f"{metric}_sd"].fillna(0), capsize=4, color=COLORS[algorithm])
        ax.set(xticks=x, xticklabels=labels, ylabel=label)
        ax.legend()
        save(fig, directory, filename)


def feature_importance(path, directory):
    table = pd.read_csv(path)
    table = table[table["decisions_with_candidates"] > 0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, algorithm in zip(axes, ("mappo", "double_dqn")):
        data = table[table["algorithm"] == algorithm].pivot_table(
            index="direction", columns="feature_group", values="action_flip_rate")
        data.plot.bar(ax=ax, rot=0, legend=False)
        ax.set(title=NAMES[algorithm], xlabel="Original decision", ylim=(0, 1))
    axes[0].set_ylabel("Mean action-flip rate across eligible seeds")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, [label.replace("_", " ") for label in labels], loc="upper center", ncol=3)
    fig.subplots_adjust(top=0.85)
    save(fig, directory, "feature_importance")


def portfolio_charts(table, seeds, directory):
    base = table[table["scenario"] == "base_test"].set_index("algorithm").loc[list(NAMES)]
    x = np.arange(len(base))
    for filename, title, metrics, ylabel in (
        ("grid_exchange", "Grid exchange on held-out base days",
         (("grid_import_kwh", "Import"), ("grid_export_kwh", "Export")), "Energy (kWh)"),
        ("energy_autarky_and_pv_utilization", "Local supply and PV utilization on base days",
         (("energy_autarky", "Demand served by PV"), ("pv_utilization_ratio", "PV utilized")), "Fraction"),
    ):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for i, (metric, label) in enumerate(metrics):
            ax.bar(x + (i - 0.5) * 0.35, base[f"{metric}_mean"], width=0.34, label=label,
                   yerr=base[f"{metric}_sd"].fillna(0), capsize=3)
        ax.set(title=title, xticks=x, xticklabels=[NAMES[key] for key in base.index], ylabel=ylabel)
        ax.legend()
        save(fig, directory, filename)

    outage_labels = {"outage_low_soc_test": "20% initial SOC",
                     "outage_stress_test": "50% initial SOC", "outage_high_soc_test": "80% initial SOC"}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for i, (key, label) in enumerate(NAMES.items()):
        data = table[table.algorithm == key].set_index("scenario").reindex(outage_labels)
        offsets = x + (i - 1) * 0.25
        ax.bar(offsets, data["outage_unmet_kwh_mean"], width=0.24, label=label, color=COLORS[key], alpha=0.75)
        if key != "idle_reference":
            for position, scenario in zip(offsets, outage_labels):
                sampled = seeds.loc[(seeds.algorithm == key) & (seeds.scenario == scenario),
                                    "outage_unmet_kwh"]
                ax.scatter(position + np.linspace(-0.045, 0.045, len(sampled)), sampled,
                           color=COLORS[key], edgecolor="white", linewidth=0.6, s=32, zorder=3)
    ax.set(title="Outage reliability by initial battery SOC", xticks=x,
           xticklabels=list(outage_labels.values()), ylabel="Unmet demand during outages (kWh)", ylim=(0, None))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    save(fig, directory, "outage_robustness")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    outage = seeds[(seeds.scenario == "outage_stress_test") & seeds.seed.notna()]
    for key, records in outage.groupby("algorithm"):
        records = records.sort_values("seed")
        ax.plot(records.seed, records.unmet_load_kwh, "o-", label=NAMES[key], color=COLORS[key])
    ax.set(title="Unmet demand across paired training seeds", xlabel="Training seed",
           xticks=sorted(outage.seed.unique()), ylabel="Unmet demand (kWh)")
    ax.legend()
    save(fig, directory, "multi_seed_performance")

    fig, ax = plt.subplots(figsize=(9, 5))
    base_outage = table[table.scenario == "outage_stress_test"].set_index("algorithm").loc[list(NAMES)]
    components = ("operating_cost", "emissions", "unmet_load", "degradation", "curtailment",
                  "infeasibility", "terminal_inventory")
    positions = np.arange(len(components))
    for i, key in enumerate(base_outage.index):
        values = [base_outage.loc[key, f"total_reward_{term}_mean"] for term in components]
        ax.barh(positions + (i - 1) * 0.25, values, height=0.24, label=NAMES[key], color=COLORS[key])
    ax.axvline(0, color="#333333", linewidth=0.8)
    ax.set(title="Shared reward components under outages", yticks=positions,
           yticklabels=[term.replace("_", " ").capitalize() for term in components],
           xlabel="Mean cumulative contribution (reward units)")
    ax.legend()
    save(fig, directory, "reward_component_analysis")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ARTIFACT_PATH)
    parser.add_argument("--training-output", type=Path)
    args = parser.parse_args()
    directory = args.output / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    logs = (args.training_output or args.output) / "training_logs"
    for algorithm in ("mappo", "double_dqn"):
        learning(logs, directory, algorithm)
    stability(logs, directory)
    table = pd.read_csv(args.output / "evaluation/algorithm_comparison.csv")
    comparisons(table, directory)
    portfolio_charts(table, pd.read_csv(args.output / "evaluation/seed_comparison.csv"), directory)
    feature_importance(args.output / "xai/feature_importance.csv", directory)


if __name__ == "__main__":
    main()
