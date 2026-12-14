"""Run the preregistered screening, promotion or confirmation stage."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _common import ROOT, write_json
from aem.config import load_yaml, deep_update
from aem.rl.advanced_protocol import date_partitions
from aem.rl.rewards import Reward
from aem.rl.training import input_checksums, train

PLAN = ROOT / "configs/person2/advanced_optimization_search.yaml"
ALGORITHMS = ("mappo", "double_dqn")
STAGES = ("screening", "promotion", "confirmation")


@dataclass(frozen=True)
class Trial:
    algorithm: str
    label: str
    seed: int
    config: dict
    protocol: dict
    output: Path


def run_trial(trial):
    run_path = trial.output / "run.json"
    if run_path.is_file():
        prior = json.loads(run_path.read_text(encoding="utf-8"))
        if prior["config"] != trial.config or prior["protocol"] != trial.protocol:
            raise ValueError(f"Existing output metadata differs from trial: {trial.output}")
        return prior["result"]
    _, run = train(trial.algorithm, trial.config, Reward.load(), trial.seed, trial.output,
                   protocol=trial.protocol)
    logs = pd.read_csv(trial.output / "training_logs" / f"{trial.algorithm}_seed{trial.seed}_validation.csv")
    best = logs.loc[logs["step"].eq(run["selected_step"])].iloc[0]
    matched = logs.loc[logs["step"].eq(trial.protocol["common_step"])].iloc[0]
    run.update(variant=trial.label, outage_served_fraction=float(best["outage_served_fraction"]),
               outage_unmet_kwh=float(best["outage_unmet_kwh"]), outage_demand_kwh=float(best["outage_demand_kwh"]),
               reliability_eligible=bool(best["reliability_eligible"]),
               common_step_validation=float(matched["selection_score"]),
               common_step_outage_served_fraction=float(matched["outage_served_fraction"]))
    write_json(run_path, {"config": trial.config, "protocol": trial.protocol, "result": run})
    return run


def run_batch(pool, trials):
    jobs = {pool.submit(run_trial, trial): trial for trial in trials}
    records = []
    for future in as_completed(jobs):
        trial = jobs[future]
        result = future.result()
        records.append(result)
        print(f"[{trial.algorithm}/{trial.label}] seed={trial.seed} steps={result['steps']} "
              f"selected={result['selected_step']} validation={result['validation_score']:.5f} "
              f"outage_served={result['outage_served_fraction']:.3f}", flush=True)
    return records


def rankings(frame, tolerance):
    rows = []
    for algorithm, group in frame.groupby("algorithm"):
        control = group[group.variant == "control"].set_index("seed")
        for label, values in group.groupby("variant"):
            trial = values.set_index("seed").sort_index()
            reference = control.loc[trial.index]
            served_delta = trial.outage_served_fraction - reference.outage_served_fraction
            unmet_delta = trial.outage_unmet_kwh - reference.outage_unmet_kwh
            reward_delta = trial.validation_score - reference.validation_score
            rows.append({"algorithm": algorithm, "variant": label, "seeds": len(trial),
                         "validation_mean": trial.validation_score.mean(),
                         "validation_sd": trial.validation_score.std(),
                         "mean_reward_delta": reward_delta.mean(),
                         "mean_unmet_delta": unmet_delta.mean(),
                         "worst_served_delta": served_delta.min(),
                         "reliability_pass": bool(unmet_delta.mean() <= 1e-9 and served_delta.min() >= -tolerance),
                         "all_checkpoint_guards_pass": bool(trial.reliability_eligible.all())})
    return pd.DataFrame(rows).sort_values(["algorithm", "reliability_pass", "all_checkpoint_guards_pass",
                                           "mean_reward_delta", "mean_unmet_delta", "variant"],
                                          ascending=[True, False, False, False, True, True])


def choose(rank, algorithm):
    trial = rank[(rank.algorithm == algorithm) & (rank.variant != "control")].iloc[0]
    return {"variant": str(trial.variant),
            "development_guard_pass": bool(trial.reliability_pass and trial.all_checkpoint_guards_pass),
            "mean_reward_delta": float(trial.mean_reward_delta)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    if not 1 <= args.jobs <= 6:
        parser.error("Use one to six single-thread CPU jobs")
    root = args.output.resolve()
    plan = load_yaml(PLAN)
    base = load_yaml(ROOT / plan["base_config"])
    dates = date_partitions(plan)
    stage = args.stage
    settings = plan["stages"][stage]
    stop = plan["stages"]["early_stopping"]
    tolerance = plan["confirmation_gate"]["max_outage_served_fraction_drop_per_seed"]
    ceilings = {key: len(plan["stages"][key]["seeds"]) * plan["stages"][key]["steps"] *
                (sum(len(plan[item]) for item in ALGORITHMS) if key == "screening" else 6 if key == "promotion" else 4)
                for key in STAGES}
    if sum(ceilings.values()) != min(2_949_120, plan["max_transitions"]):
        raise ValueError("Stages do not match the approved transitions budget")
    root.mkdir(parents=True, exist_ok=True)
    fingerprint = sha256(PLAN.read_bytes()).hexdigest()
    manifest = {"plan_sha256": fingerprint, "input_sha256": input_checksums(),
                "stage_ceilings": ceilings, "total_ceiling": sum(ceilings.values())}
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Cannot resume an experiment after changing its plan or inputs")
    elif stage == "screening":
        write_json(manifest_path, manifest)
    else:
        raise ValueError("Screening must establish the experiment manifest")
    stage_dir = root / stage
    stage_dir.mkdir(exist_ok=True)
    if (stage_dir / "stage_summary.csv").exists():
        raise FileExistsError("This stage already completed")

    def load_prior(name):
        return json.loads((root / name / "decisions.json").read_text(encoding="utf-8"))

    variants = {}
    for algorithm in ALGORITHMS:
        if stage == "screening":
            variants[algorithm] = {label: (patch, None) for label, patch in plan[algorithm].items()}
        elif stage == "promotion":
            name = load_prior("screening")[algorithm]["variant"]
            variants[algorithm] = {"control": ({}, None), "selected_nominal": (plan[algorithm][name], None),
                                   "selected_augmented": (plan[algorithm][name], plan["training_augmentation"])}
        else:
            name = load_prior("screening")[algorithm]["variant"]
            finalist = load_prior("promotion")[algorithm]["variant"]
            augmentation = plan["training_augmentation"] if finalist == "selected_augmented" else None
            variants[algorithm] = {"control": ({}, None), "finalist": (plan[algorithm][name], augmentation)}

    def trial_list(for_controls, controls=()):
        lookup = {(row["algorithm"], row["seed"]): row for row in controls}
        trials = []
        for algorithm in ALGORITHMS:
            for label, (override, augmentation) in variants[algorithm].items():
                if (label == "control") != for_controls:
                    continue
                for seed in settings["seeds"]:
                    config = deep_update(base, override)
                    config.update(timesteps=settings["steps"], validation_interval=settings["validation_interval"],
                                  seeds=settings["seeds"])
                    protocol = {"train_days": list(dates["train"]), "validation_days": list(dates["validation"]),
                                "stage": stage, "variant": label, "augmentation": augmentation,
                                "search_plan_sha256": fingerprint,
                                "common_step": settings.get("earliest_stop", settings["steps"])}
                    if stage != "screening":
                        protocol["early_stopping"] = stop | {"earliest_stop": settings["earliest_stop"]}
                        if label != "control":
                            reference = lookup[algorithm, seed]
                            protocol["minimum_outage_fraction"] = reference["outage_served_fraction"] - tolerance
                    trials.append(Trial(algorithm, label, seed, config, protocol,
                                        stage_dir / algorithm / label / f"seed{seed}"))
        return trials

    controls = trial_list(True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        fixed = run_batch(pool, controls)
        candidates = trial_list(False, fixed)
        if sum(trial.config["timesteps"] for trial in (*controls, *candidates)) != ceilings[stage]:
            raise AssertionError("Trial list exceeds or differs from preregistered cost")
        results = pd.DataFrame([*fixed, *run_batch(pool, candidates)]).sort_values(["algorithm", "variant", "seed"])
    if (results.steps > results.step_budget).any() or results.steps.sum() > ceilings[stage]:
        raise AssertionError("Stage exceeded its budget")
    table = rankings(results, tolerance)
    decisions = {algorithm: choose(table, algorithm) for algorithm in ALGORITHMS}
    table.to_csv(stage_dir / "validation_ranking.csv", index=False)
    write_json(stage_dir / "decisions.json", decisions)
    results.to_csv(stage_dir / "stage_summary.csv", index=False)
    print(f"{stage}: {int(results.steps.sum()):,}/{ceilings[stage]:,} transitions. {decisions}", flush=True)


if __name__ == "__main__":
    main()
