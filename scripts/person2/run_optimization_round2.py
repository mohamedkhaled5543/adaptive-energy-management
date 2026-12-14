"""Run the bounded Round 2 smoke or matched, validation-only screening stage."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd

from _common import ROOT, write_json
from audit_optimization_round2 import hourly_totals, reconcile
from evaluate_advanced_optimization import verify_physics
from aem.config import deep_update, load_yaml
from aem.rl.advanced_protocol import date_partitions, validation_environments
from aem.rl.checkpoints import load_checkpoint
from aem.rl.evaluation import rollout
from aem.rl.rewards import Reward
from aem.rl.training import input_checksums, train

PLAN = ROOT / "configs/person2/optimization_round2/experiment.yaml"
PAIR_METRICS = (
    "validation_reward_per_hour", "net_energy_cost_eur", "import_emissions_kg", "unmet_load_kwh",
    "outage_unmet_kwh", "outage_served_fraction", "energy_autarky", "pv_utilization_ratio",
    "battery_fade_kwh", "battery_discharge_kwh", "degradation_replacement_eur", "runtime_seconds",
    "inference_seconds_per_decision",
)


def trial(job):
    algorithm, variant, seed, config, reward, protocol, output = job
    episodes, run = train(algorithm, config, reward, seed, output, smoke=protocol["stage"] == "smoke",
                          protocol=protocol)
    path = Path(run["checkpoint"])
    model, metadata = load_checkpoint(path)
    if (metadata["algorithm"], metadata["seed"], metadata["step"]) != (algorithm, seed, config["timesteps"]):
        raise AssertionError(f"Unexpected reloaded checkpoint: {path}")
    inference_seconds = 0.0

    def timed_act(observation):
        nonlocal inference_seconds
        start = perf_counter()
        action = model.act(observation)
        inference_seconds += perf_counter() - start
        return action

    frames, details = [], []
    environments = validation_environments(config, reward, protocol["validation_days"])
    for env in environments:
        blocks = [rollout(env, start, SimpleNamespace(act=timed_act)) for start in env.episodes]
        max_residual = max(verify_physics(block, env.system_config) for block in blocks)
        condition = hourly_totals(pd.concat(blocks, ignore_index=True))
        details.append({"condition": env.scenario.name, "max_physical_residual_kwh": max_residual, **condition})
        frames.extend(blocks)
    validation = float(np.mean([row["reward_per_hour"] for row in details]))
    reconcile(validation, run["validation_score"], "reloaded greedy validation score")
    totals = hourly_totals(pd.concat(frames, ignore_index=True))
    battery = environments[0].system_config.battery
    result = {
        **run, **totals, "variant": variant, "validation_reward_per_hour": validation,
        "training_reward": float(episodes.reward.sum()),
        "training_reward_per_hour": float(episodes.reward.sum() / episodes.hours.sum()),
        "degradation_replacement_eur": (totals["battery_discharge_kwh"] * battery.usable_capacity_kwh
                                        * battery.replacement_cost_eur_per_kwh / battery.warranty_throughput_kwh),
        "inference_seconds_per_decision": inference_seconds / totals["hours"],
        "max_physical_residual_kwh": max(row["max_physical_residual_kwh"] for row in details),
        "checkpoint_sha256": sha256(path.read_bytes()).hexdigest(),
    }
    pd.DataFrame(details).to_csv(output / "validation_replay.csv", index=False)
    write_json(output / "resolved_config.json", {"config": config, "protocol": protocol})
    return result


def compare(results, config, output):
    deltas, gates = [], []
    for algorithm, group in results.groupby("algorithm"):
        control = group[group.variant.eq("control")].set_index("seed").sort_index()
        candidate = group[~group.variant.eq("control")].set_index("seed").sort_index()
        if not control.index.equals(candidate.index):
            raise ValueError("Screening requires complete seed pairs")
        delta = candidate[list(PAIR_METRICS)] - control[list(PAIR_METRICS)]
        deltas.append(delta.assign(algorithm=algorithm, variant=candidate.variant))
        checks = {
            "reward": delta.validation_reward_per_hour.mean() >= config["minimum_reward_delta_per_hour"],
            "unmet": delta.outage_unmet_kwh.mean() <= -config["minimum_paired_mean_outage_unmet_improvement_kwh"] + 1e-9,
            "worst_seed_coverage": delta.outage_served_fraction.min() >= -config["maximum_per_seed_outage_served_fraction_drop"],
            "wear": candidate.battery_fade_kwh.mean() <= control.battery_fade_kwh.mean()
            * (1 + config["maximum_mean_relative_fade_increase"]) + 1e-9,
        }
        gates.append({"algorithm": algorithm, "variant": candidate.variant.iloc[0], **checks,
                      "eligible_for_extended_review": all(checks.values())})
    paired = pd.concat(deltas).reset_index()
    paired.to_csv(output / "paired_screening_differences.csv", index=False)
    summary = paired.groupby(["algorithm", "variant"])[list(PAIR_METRICS)].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.to_csv(output / "paired_screening_summary.csv")
    pd.DataFrame(gates).to_csv(output / "screening_gates.csv", index=False)
    plot(results, output)


def plot(results, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    metrics = (("validation_reward_per_hour", "Validation reward per hour"),
               ("outage_unmet_kwh", "Unmet outage demand (kWh)"))
    for row, (algorithm, group) in zip(axes, results.groupby("algorithm")):
        labels = ["control", group.loc[~group.variant.eq("control"), "variant"].iloc[0]]
        for ax, (metric, title) in zip(row, metrics):
            values = group.pivot(index="seed", columns="variant", values=metric)[labels]
            for seed, points in values.iterrows():
                ax.plot(labels, points, marker="o", label=f"Seed {seed}")
            ax.set_title(f"{algorithm.upper()} · {title}")
            ax.grid(axis="y", alpha=0.25)
            ax.legend()
    fig.savefig(output / "screening_comparison.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "screening"), required=True)
    parser.add_argument("--audit-pass", type=Path, required=True)
    parser.add_argument("--smoke-pass", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=2)
    args = parser.parse_args()
    inputs = input_checksums()
    audit = json.loads(args.audit_pass.read_text(encoding="utf-8"))
    if audit["input_sha256"] != inputs or audit["replayed_hours"] <= 0 or audit["max_physical_residual_kwh"] > 1e-9:
        raise ValueError("A reconciled historical physical audit with matching inputs is required")
    plan = load_yaml(PLAN)
    base_path, reward_path = (ROOT / plan[key] for key in ("base_config", "reward_config"))
    identity = {"plan_sha256": sha256(PLAN.read_bytes()).hexdigest(), "input_sha256": inputs,
                "base_sha256": sha256(base_path.read_bytes()).hexdigest(),
                "reward_sha256": sha256(reward_path.read_bytes()).hexdigest()}
    if args.stage == "screening":
        if args.smoke_pass is None or json.loads(args.smoke_pass.read_text(encoding="utf-8")) != identity:
            parser.error("Screening needs a completed smoke run with the same plan and inputs")
    settings = plan["stages"][args.stage]
    steps, seeds = settings["steps"], settings["seeds"]
    dates = date_partitions(plan)
    base, reward = load_yaml(base_path), Reward.load(reward_path)
    base.update(timesteps=steps, validation_interval=steps, seeds=seeds)
    output = args.output.resolve()
    jobs = []
    for algorithm, challenger in plan["challengers"].items():
        variants = {"control": base, challenger["id"]: deep_update(base, challenger["overrides"])}
        for variant, config in variants.items():
            for seed in seeds:
                protocol = {"train_days": list(dates["train"]), "validation_days": list(dates["validation"]),
                            "stage": args.stage, "variant": variant, "search_plan_sha256": identity["plan_sha256"]}
                jobs.append((algorithm, variant, seed, config, reward, protocol,
                             output / algorithm / variant / f"seed{seed}"))
    ceiling = 4096 if args.stage == "smoke" else plan["stages"]["max_screening_transitions"]
    if len(jobs) * steps > ceiling:
        raise ValueError("Transition budget exceeded")
    output.mkdir(parents=True, exist_ok=False)
    manifest = {**identity, "stage": args.stage, "transition_ceiling": ceiling, "dates": dates,
                "seeds": seeds, "jobs": args.jobs}
    write_json(output / "manifest.json", manifest)
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = pd.DataFrame(pool.map(trial, jobs))
    if results.steps.sum() != len(jobs) * steps:
        raise AssertionError("Matched training budgets were not completed")
    results.to_csv(output / "results.csv", index=False)
    if args.stage == "screening":
        compare(results, plan["screening_gate"], output)
    else:
        write_json(output / "smoke_pass.json", identity)
    write_json(output / "completed.json", {"wall_seconds": perf_counter() - started,
                                           "training_transitions": int(results.steps.sum())})


if __name__ == "__main__":
    main()
