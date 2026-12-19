"""Summarize optimization telemetry and plot measured action frequencies."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import ROOT
from aem.config import load_yaml

DEFAULT_OUTPUT = ROOT / "artifacts/person2/final_optimization"
ALGORITHMS = {"mappo": "MAPPO", "double_dqn": "Independent Double DQN"}
COLORS = {"mappo": "#18796b", "double_dqn": "#325fb3"}
DIAGNOSTICS = {
    "mappo": (
        ("Entropy per actor (nats)", ("battery_entropy", "grid_entropy")),
        ("Clipped policy loss", ("battery_policy_loss", "grid_policy_loss")),
        ("Critic mean squared error", ("value_loss",)),
        ("Pre-clip gradient norm", ("gradient_norm",)),
    ),
    "double_dqn": (
        ("Epsilon and replay fill fraction", ("epsilon", "replay_fill_fraction")),
        ("Huber TD loss", ("battery_loss", "grid_loss")),
        ("Mean absolute selected Q", ("battery_chosen_q_abs_mean", "grid_chosen_q_abs_mean")),
        ("Pre-clip gradient norm", ("battery_gradient_norm", "grid_gradient_norm")),
    ),
}


def summarize_updates(output):
    logs = output / "training_logs"
    figures = output / "figures"
    results, windows = [], []
    for algorithm, label in ALGORITHMS.items():
        updates = pd.concat([pd.read_csv(path) for path in sorted(logs.glob(f"{algorithm}_seed*_updates.csv"))],
                            ignore_index=True)
        actions = pd.concat([pd.read_csv(path) for path in sorted(logs.glob(f"{algorithm}_seed*_actions.csv"))],
                            ignore_index=True)
        actions.insert(0, "algorithm", algorithm)
        windows.append(actions)
        if algorithm == "double_dqn":
            config = pd.read_csv(logs / f"{algorithm}_runs.csv")
            # The actual run records fill the replay buffer to its configured capacity.
            capacity = updates.groupby("seed")["replay_size"].transform("max")
            settings = load_yaml(logs / f"{algorithm}_config.yaml")["double_dqn"]
            updates["replay_fill_fraction"] = updates["replay_size"] / settings["replay_size"]
            if (config["steps"].min() >= settings["replay_size"] and
                    not capacity.eq(settings["replay_size"]).all()):
                raise ValueError("Replay did not reach its configured capacity")
        metrics = [field for _, fields in DIAGNOSTICS[algorithm] for field in fields]
        if algorithm == "double_dqn":
            metrics += ["replay_size", "target_syncs_before_update", "battery_target_abs_mean",
                        "grid_target_abs_mean", "battery_chosen_q_abs_max", "grid_chosen_q_abs_max",
                        "battery_td_abs_mean", "grid_td_abs_mean"]
        if not np.isfinite(updates[metrics].to_numpy()).all():
            raise ValueError(f"{algorithm} update telemetry contains nonfinite values")
        for seed, group in updates.groupby("seed"):
            first, last = group["step"].min(), group["step"].max()
            midpoint = last - (last - first) / 8
            tail = group[group["step"] >= midpoint]
            for metric in metrics:
                results.append({"algorithm": algorithm, "seed": seed, "metric": metric,
                                "first_update": group[metric].iloc[0], "last_update": group[metric].iloc[-1],
                                "final_eighth_mean": tail[metric].mean(), "run_maximum": group[metric].max()})

        fig, axes = plt.subplots(2, 2, figsize=(10.8, 7), constrained_layout=True)
        for ax, (title, fields) in zip(axes.flat, DIAGNOSTICS[algorithm]):
            for field in fields:
                records = updates.groupby("step")[field].mean()
                window = max(1, len(records) // 64)
                smoothed = records.rolling(window, min_periods=1).mean()
                ax.plot(smoothed.index, smoothed, label=field.replace("_", " "))
            ax.set(title=title, xlabel="Training transitions")
            ax.legend(fontsize=8, frameon=False)
            ax.grid(alpha=0.18)
        fig.suptitle(f"{label} update diagnostics")
        fig.savefig(figures / f"{algorithm}_update_diagnostics.png", dpi=175, bbox_inches="tight")
        plt.close(fig)
    pd.DataFrame(results).to_csv(logs / "training_diagnostics.csv", index=False)
    pd.concat(windows, ignore_index=True).to_csv(logs / "training_action_distributions.csv", index=False)


def plot_actions(output):
    records = pd.read_csv(output / "evaluation/action_distributions.csv")
    conditions = (("base_test", "connected", "Base test · grid connected"),
                  ("outage_stress_test", "outage", "Outage test · grid disconnected"))
    channels = (("battery", "Requested battery action"),
                ("battery_applied", "Physically applied battery dispatch"), ("grid", "Selected grid action"))
    fig, axes = plt.subplots(3, 2, figsize=(13, 9), constrained_layout=True)
    for col, (scenario, status, condition) in enumerate(conditions):
        for row, (channel, label) in enumerate(channels):
            ax = axes[row, col]
            subset = records[(records.scenario == scenario) & (records.grid_status == status) &
                             (records.channel == channel)]
            ids = sorted(subset.action.unique())
            x = np.arange(len(ids))
            for index, algorithm in enumerate(ALGORITHMS):
                profile = subset[subset.algorithm == algorithm].groupby("action")["fraction"].mean().reindex(ids)
                ax.bar(x + (index - 0.5) * 0.36, 100 * profile, width=0.35, color=COLORS[algorithm],
                       label=ALGORITHMS[algorithm])
            if channel == "battery_applied":
                labels = ("Discharge", "Idle", "Charge")
            elif channel == "battery":
                labels = ("Full discharge", "Half discharge", "Idle", "Half charge", "Full charge")
            else:
                labels = tuple(f"Grid {int(action)}" for action in ids)
            ax.set(title=f"{label} | {condition}", ylabel="Share of hours (%)",
                   xticks=x, xticklabels=labels, ylim=(0, 100))
            ax.grid(axis="y", alpha=0.18)
            ax.set_axisbelow(True)
            if channel == "battery":
                ax.tick_params(axis="x", labelrotation=13)
    axes[0, 0].legend(loc="upper right", fontsize=8, frameon=False)
    fig.suptitle(f"Held-out decisions and dispatch across {records.seed.nunique()} trained seeds")
    fig.savefig(output / "figures/action_distributions.png", dpi=175, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    (args.output / "figures").mkdir(parents=True, exist_ok=True)
    summarize_updates(args.output)
    plot_actions(args.output)


if __name__ == "__main__":
    main()
