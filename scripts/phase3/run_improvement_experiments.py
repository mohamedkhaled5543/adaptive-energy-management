"""Comprehensive-improvement training experiments (validation-only selection).

Stages:
  mappo_screen   7 candidate packages x seeds 17/29 x 49,152 steps
  mappo_confirm  named packages x seeds 17/29/43 x 131,072 steps
  final_mappo    named package x seeds 17/29/43/59/71 x 131,072 steps
  final_dqn      original config x seeds 59/71 x 131,072 steps
  ablation       Double DQN reward variants x seeds 17/29 x 65,536 steps

Every run is resumable: a completed run (summary.json present) is skipped.
Test data is never touched here; train() selects checkpoints on validation.
"""
import argparse
import copy
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from aem.config import load_yaml
from aem.rl.rewards import Reward
from aem.rl.training import train

OUT = ROOT / "artifacts/phase3/improvement"
BASE_CONFIG = load_yaml(ROOT / "configs/person2/final_optimization.yaml")
BASE_REWARD = load_yaml(ROOT / "configs/person2/reward.yaml")

SEPARATE = dict(actor_lr=3e-4, critic_lr=1e-3, critic_loss="huber",
                value_weight=0.1, entropy=0.01, rollout_size=1024)

MAPPO_PACKAGES = {
    "control": {},
    "separate_only": dict(actor_lr=1e-4, critic_lr=1e-4),
    "huber_low_value": dict(critic_loss="huber", value_weight=0.05),
    "separate_package": dict(SEPARATE),
    "separate_strong_actor": dict(actor_lr=1e-3, critic_lr=3e-4, critic_loss="huber",
                                  value_weight=0.05, entropy=0.005, rollout_size=1024),
    "separate_outage50": dict(SEPARATE, _outage_probability=0.5),
    "separate_long_horizon": dict(SEPARATE, _gamma=0.995, _gae_lambda=0.98),
    # Stage-2 refinement around the screening winner (validation only).
    "strong_outage50": dict(actor_lr=1e-3, critic_lr=3e-4, critic_loss="huber",
                            value_weight=0.05, entropy=0.005, rollout_size=1024,
                            _outage_probability=0.5),
    "strong_actor5e4": dict(actor_lr=5e-4, critic_lr=3e-4, critic_loss="huber",
                            value_weight=0.05, entropy=0.005, rollout_size=1024),
    "strong_actor2e3": dict(actor_lr=2e-3, critic_lr=3e-4, critic_loss="huber",
                            value_weight=0.05, entropy=0.005, rollout_size=1024),
    "strong_rollout2048": dict(actor_lr=1e-3, critic_lr=3e-4, critic_loss="huber",
                               value_weight=0.05, entropy=0.005, rollout_size=2048),
    "strong_epochs8": dict(actor_lr=1e-3, critic_lr=3e-4, critic_loss="huber",
                           value_weight=0.05, entropy=0.005, rollout_size=1024, epochs=8),
    "strong_entropy001": dict(actor_lr=1e-3, critic_lr=3e-4, critic_loss="huber",
                              value_weight=0.05, entropy=0.001, rollout_size=1024),
}
MAPPO_PACKAGES["strong_epochs8_outage50"] = dict(
    actor_lr=1e-3, critic_lr=3e-4, critic_loss="huber", value_weight=0.05,
    entropy=0.005, rollout_size=1024, epochs=8, _outage_probability=0.5)
SCREEN2_PACKAGES = ("strong_outage50", "strong_actor5e4", "strong_actor2e3",
                    "strong_rollout2048", "strong_epochs8", "strong_entropy001")


def mappo_config(package, timesteps, seeds):
    config = copy.deepcopy(BASE_CONFIG)
    config.update(timesteps=timesteps, validation_interval=16384, seeds=list(seeds))
    overrides = dict(MAPPO_PACKAGES[package])
    if "_outage_probability" in overrides:
        config["training_outage_probability"] = overrides.pop("_outage_probability")
    if "_gamma" in overrides:
        config["gamma"] = overrides.pop("_gamma")
    if "_gae_lambda" in overrides:
        config["mappo"]["gae_lambda"] = overrides.pop("_gae_lambda")
    config["mappo"].update(overrides)
    return config


def reward_variant(name):
    reward = copy.deepcopy(BASE_REWARD)
    if name == "control":
        pass
    elif name == "no_degradation":
        reward["components"]["degradation"]["weight"] = 0.0
    elif name == "no_terminal":
        reward["terminal_inventory_eur_per_kwh"] = 0.0
    elif name == "double_terminal":
        reward["terminal_inventory_eur_per_kwh"] = 0.24
    elif name == "no_emissions":
        reward["components"]["emissions"]["weight"] = 0.0
    elif name == "unmet10":
        reward["components"]["unmet_load"]["weight"] = 10.0
    elif name == "unmet40":
        reward["components"]["unmet_load"]["weight"] = 40.0
    else:
        raise KeyError(name)
    return Reward(**reward)


ABLATIONS = ("control", "no_degradation", "no_terminal", "double_terminal",
             "no_emissions", "unmet10", "unmet40")


def run_one(job):
    algorithm, label, seed, config, reward_name, output = job
    output = Path(output)
    summary_path = output / "summary.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text())
    output.mkdir(parents=True, exist_ok=True)
    reward = reward_variant(reward_name)
    (output / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    (output / "reward.yaml").write_text(yaml.safe_dump(asdict(reward), sort_keys=False))
    _, run = train(algorithm, config, reward, seed, output)
    validation = pd.read_csv(output / "training_logs" / f"{algorithm}_seed{seed}_validation.csv")
    updates = pd.read_csv(output / "training_logs" / f"{algorithm}_seed{seed}_updates.csv")
    best = validation.loc[validation["selection_score"].idxmax()]
    summary = {
        "algorithm": algorithm, "label": label, "seed": seed,
        "timesteps": config["timesteps"], "reward_variant": reward_name,
        "runtime_seconds": run["runtime_seconds"],
        "selected_step": int(run["selected_step"]),
        "validation_best": float(run["validation_score"]),
        "validation_first": float(validation["selection_score"].iloc[0]),
        "validation_final": float(validation["selection_score"].iloc[-1]),
        "best_base_validation_reward_per_hour": float(best.get("base_validation_reward_per_hour", float("nan"))),
        "best_outage_validation_reward_per_hour": float(best.get("outage_validation_reward_per_hour", float("nan"))),
        "best_outage_validation_served_energy_fraction": float(best.get("outage_validation_served_energy_fraction", float("nan"))),
        "best_outage_validation_unmet_kwh": float(best.get("outage_validation_unmet_load_kwh", float("nan"))),
        "checkpoint": str(Path(run["checkpoint"]).relative_to(ROOT)),
    }
    if algorithm == "mappo" and len(updates):
        tail = updates.tail(max(1, len(updates) // 4))
        summary.update(
            final_quarter_battery_entropy=float(tail["battery_entropy"].mean()),
            final_quarter_grid_entropy=float(tail["grid_entropy"].mean()),
            final_quarter_value_loss=float(tail["value_loss"].mean()),
            final_quarter_gradient_norm=float(tail["gradient_norm"].mean()),
        )
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def jobs_for(stage, packages):
    jobs = []
    if stage == "mappo_screen":
        for package in MAPPO_PACKAGES:
            for seed in (17, 29):
                jobs.append(("mappo", package, seed,
                             mappo_config(package, 49152, (17, 29)), "control",
                             str(OUT / "mappo_screen" / package / f"seed{seed}")))
    elif stage == "mappo_screen2":
        for package in (packages or SCREEN2_PACKAGES):
            for seed in (17, 29):
                jobs.append(("mappo", package, seed,
                             mappo_config(package, 49152, (17, 29)), "control",
                             str(OUT / "mappo_screen2" / package / f"seed{seed}")))
    elif stage == "mappo_confirm":
        for package in packages:
            for seed in (17, 29, 43):
                jobs.append(("mappo", package, seed,
                             mappo_config(package, 131072, (17, 29, 43)), "control",
                             str(OUT / "mappo_confirm" / package / f"seed{seed}")))
    elif stage == "final_mappo":
        package = packages[0]
        for seed in (17, 29, 43, 59, 71):
            # Reuse confirmation runs for overlapping seeds when present.
            confirm = OUT / "mappo_confirm" / package / f"seed{seed}"
            target = confirm if (confirm / "summary.json").exists() else OUT / "final" / "mappo" / f"seed{seed}"
            jobs.append(("mappo", package, seed,
                         mappo_config(package, 131072, (17, 29, 43, 59, 71)), "control",
                         str(target)))
    elif stage == "final_dqn":
        config = copy.deepcopy(BASE_CONFIG)
        config.update(timesteps=131072, validation_interval=16384, seeds=[59, 71])
        for seed in (59, 71):
            jobs.append(("double_dqn", "original_config", seed, copy.deepcopy(config),
                         "control", str(OUT / "final" / "double_dqn" / f"seed{seed}")))
    elif stage == "ablation":
        config = copy.deepcopy(BASE_CONFIG)
        config.update(timesteps=65536, validation_interval=16384, seeds=[17, 29])
        for variant in ABLATIONS:
            for seed in (17, 29):
                jobs.append(("double_dqn", variant, seed, copy.deepcopy(config), variant,
                             str(OUT / "ablation" / variant / f"seed{seed}")))
    else:
        raise KeyError(stage)
    return jobs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("mappo_screen", "mappo_screen2", "mappo_confirm", "final_mappo",
                                          "final_dqn", "ablation"))
    parser.add_argument("--packages", nargs="*", default=[])
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    jobs = jobs_for(args.stage, args.packages)
    print(f"{args.stage}: {len(jobs)} runs, {args.jobs} parallel", flush=True)
    if args.jobs == 1:
        results = [run_one(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(run_one, jobs))
    frame = pd.DataFrame(results).sort_values(["label", "seed"])
    out = OUT / f"{args.stage}_summary.csv"
    frame.to_csv(out, index=False)
    print(frame.to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
