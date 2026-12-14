"""Screen an isolated training outage timing change with a fixed transition budget."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from _common import ROOT, write_json
from audit_optimization_round2 import HISTORICAL_RESERVED, PERSON2, SELECTED, hourly_totals, reconcile
from evaluate_advanced_optimization import sign_flip_p, verify_physics
from run_optimization_round2 import PAIR_METRICS, compare, trial
from aem.config import load_yaml
from aem.rl.advanced_protocol import date_partitions, reserved_panel
from aem.rl.checkpoints import load_checkpoint
from aem.rl.environment import EnergyEnv
from aem.rl.evaluation import rollout
from aem.rl.rewards import Reward
from aem.rl.training import input_checksums

PLAN = ROOT / "configs/person2/optimization_round2/randomized_evening_outage.yaml"
ALGORITHMS = ("mappo", "double_dqn")
ARMS = ("control", "randomized_evening")
PROTECTION_MANIFEST = PERSON2 / "optimization_round2/checkpoint_sha256_manifest.csv"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def protected_hashes():
    phase2_manifest = dict(
        (path, value) for value, path in
        (line.split(maxsplit=1) for line in
         (PERSON2 / "phase2_submission/SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if line.strip())
    )
    roster = json.loads((HISTORICAL_RESERVED / "frozen_roster.json").read_text(encoding="utf-8"))["checkpoints"]
    rows = pd.read_csv(PROTECTION_MANIFEST).to_dict("records")
    hashes = {}
    expected_names = {f"{algorithm}_seed{seed}.pt" for algorithm in ALGORITHMS for seed in (17, 29, 43)}
    if len(rows) != 6 or {Path(row["archive"]).name for row in rows} != expected_names:
        raise ValueError("The six historical checkpoint names were not found")
    for row in rows:
        name = Path(row["archive"]).name
        algorithm, seed = name.removesuffix(".pt").split("_seed")
        archive = PERSON2 / "PHASE2_ORIGINAL_BACKUP/checkpoints" / name
        selected = SELECTED / "checkpoints" / name
        frozen = next(item for item in roster
                      if (item["controller"], item["seed"]) == (f"existing_{algorithm}", int(seed)))
        expected = (phase2_manifest[f"artifacts/person2/engineering_audit/checkpoints/{name}"], frozen["sha256"])
        for path, reference in zip((archive, selected), expected):
            actual = digest(path)
            if actual != reference:
                raise ValueError(f"Protected checkpoint differs from its historical manifest: {path}")
            hashes[path.relative_to(ROOT).as_posix()] = actual
    return hashes


def record_exposure(results, output, starts_by_arm):
    records = []
    for algorithm in ALGORITHMS:
        seeds = results.loc[results.algorithm.eq(algorithm), "seed"].unique()
        for seed in seeds:
            schedules = {}
            for arm in ARMS:
                directory = output / algorithm / arm / f"seed{seed}/training_logs"
                episodes = pd.read_csv(directory / f"{algorithm}_seed{seed}_episodes.csv")
                schedules[arm] = episodes[["start", "hours", "synthetic_outage"]]
                hours = episodes["outage_start_hour_local"]
                outage = episodes["synthetic_outage"]
                if not hours[outage].isin(starts_by_arm[arm]).all() or hours[~outage].notna().any():
                    raise AssertionError(f"Unregistered outage start time in {algorithm}/{arm}/{seed}")
                records.append({"algorithm": algorithm, "variant": arm, "seed": seed,
                                "episodes": len(episodes), "outage_episodes": int(outage.sum()),
                                **{f"outage_start_{hour}": int(hours.eq(hour).sum())
                                   for hour in starts_by_arm["randomized_evening"]}})
            pd.testing.assert_frame_equal(schedules["control"], schedules["randomized_evening"])
    pd.DataFrame(records).to_csv(output / "matched_training_exposure.csv", index=False)


def summarize_pairs(output):
    paired = pd.read_csv(output / "paired_screening_differences.csv")
    records = []
    for algorithm, group in paired.groupby("algorithm"):
        for metric in PAIR_METRICS:
            delta = group[metric]
            sd = delta.std(ddof=1)
            margin = 3.182446305 * sd / np.sqrt(len(delta))
            records.append({"algorithm": algorithm, "metric": metric, "pairs": len(delta),
                            "mean": delta.mean(), "sample_sd": sd, "ci95_low": delta.mean() - margin,
                            "ci95_high": delta.mean() + margin, "positive_pairs": int(delta.gt(0).sum()),
                            "negative_pairs": int(delta.lt(0).sum())})
    pd.DataFrame(records).to_csv(output / "paired_seed_statistics.csv", index=False)


def compare_conditions(results, output):
    records = []
    for row in results.itertuples():
        replay = pd.read_csv(Path(row.checkpoint).parents[1] / "validation_replay.csv")
        records.append(replay.assign(algorithm=row.algorithm, variant=row.variant, seed=row.seed))
    table = pd.concat(records, ignore_index=True)
    table.to_csv(output / "validation_condition_kpis.csv", index=False)
    key = ["algorithm", "seed", "condition"]
    columns = ["reward_per_hour", "outage_served_fraction", "outage_unmet_kwh", "unmet_load_kwh",
               "battery_fade_kwh", "net_energy_cost_eur", "import_emissions_kg"]
    paired = [table.loc[table.variant.eq(arm)].set_index(key).sort_index()[columns] for arm in ARMS]
    if not paired[0].index.equals(paired[1].index):
        raise AssertionError("Condition-level replay has incomplete pairs")
    (paired[1] - paired[0]).to_csv(output / "paired_validation_condition_differences.csv")


def evaluate_reserved(results, dates, settings, reward, output, gate_cfg):
    """Open the unchanged reserved panel only for an algorithm that passed validation."""
    scenarios = reserved_panel(dates, settings["reserved_synthetic_profile"])
    scenario_manifest = [
        {"condition": condition, "name": scenario.name, "dates": scenario.days(),
         "initial_soc": scenario.initial_soc, "capacity_fraction": scenario.initial_capacity_fraction,
         "overrides": scenario.overrides, "outage": scenario.outage}
        for condition, scenario in scenarios
    ]
    historical = json.loads((HISTORICAL_RESERVED / "scenario_manifest.json").read_text(encoding="utf-8"))
    if scenario_manifest != historical:
        raise AssertionError("Reserved panel differs from the original locked scenarios")
    write_json(output / "reserved_scenario_manifest.json", scenario_manifest)
    torch.set_num_threads(1)
    panel = [(name, EnergyEnv(scenario, reward, full_blocks=True, outage_control="agent"))
             for name, scenario in scenarios]
    roster = [(row.variant, row.seed, Path(row.checkpoint)) for row in results.itertuples()]
    algorithm = results.algorithm.iloc[0]
    roster.extend(("retained", seed, SELECTED / "checkpoints" / f"{algorithm}_seed{seed}.pt")
                  for seed in (17, 29, 43))
    identifiers = [{"variant": arm, "seed": seed, "checkpoint": str(path), "sha256": digest(path)}
                   for arm, seed, path in roster]
    write_json(output / f"reserved_roster_{algorithm}.json", identifiers)
    records = []
    for arm, seed, path in roster:
        model, _ = load_checkpoint(path)
        groups, max_residual = {}, 0.0
        for condition, env in panel:
            for start in env.episodes:
                frame = rollout(env, start, model)
                residual = verify_physics(frame, env.system_config)
                max_residual = max(max_residual, residual)
                groups.setdefault(condition, []).append(frame)
        groups["joint_stress"] = groups["low_soc"] + groups["high_soc"]
        for condition, frames in groups.items():
            records.append({"variant": arm, "seed": seed, "condition": condition,
                            "max_physical_residual_kwh": max_residual,
                            **hourly_totals(pd.concat(frames, ignore_index=True))})
    table = pd.DataFrame(records)
    table.to_csv(output / f"reserved_kpis_{algorithm}.csv", index=False)
    joint = table.loc[table.condition.eq("joint_stress")].set_index(["variant", "seed"])
    cols = [
        "reward_per_hour", "outage_unmet_kwh", "outage_served_fraction", "battery_fade_kwh",
        "net_energy_cost_eur", "import_emissions_kg",
    ]
    control, challenger, retained = (joint.loc[arm, cols] for arm in (*ARMS, "retained"))
    delta = challenger - control
    delta.to_csv(output / f"reserved_paired_differences_{algorithm}.csv")
    significance = settings["confirmation_gate"]["one_sided_p_threshold_per_algorithm"]
    tolerance = settings["confirmation_gate"]["max_outage_served_fraction_drop_per_seed"]
    p_value = sign_flip_p(delta.reward_per_hour)
    return {
        "reserved_reward_pass": bool(delta.reward_per_hour.mean() > 0 and p_value < significance),
        "reserved_p_one_sided": p_value,
        "reserved_reliability_pass": bool(delta.outage_unmet_kwh.mean() <= 1e-9
                                          and delta.outage_served_fraction.min() >= -tolerance),
        "reserved_wear_pass": bool(challenger.battery_fade_kwh.mean()
                                   <= control.battery_fade_kwh.mean() *
                                   (1 + gate_cfg["maximum_mean_relative_fade_increase"]) + 1e-9),
        "competitive_with_retained": bool(challenger.reward_per_hour.mean() >= retained.reward_per_hour.mean()
                                          and challenger.outage_unmet_kwh.mean() <= retained.outage_unmet_kwh.mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=4)
    args = parser.parse_args()
    start = perf_counter()
    protected = protected_hashes()
    plan = load_yaml(PLAN)
    shared = load_yaml(ROOT / plan["baseline_protocol"])
    reserved = load_yaml(ROOT / plan["reserved_protocol"])
    dates = date_partitions(shared)
    if dates != date_partitions(reserved):
        raise ValueError("The development and reserved date windows must match the earlier protocol")
    base_path, reward_path = (ROOT / shared[key] for key in ("base_config", "reward_config"))
    base, reward = load_yaml(base_path), Reward.load(reward_path)
    seeds, steps = plan["seeds"], plan["transitions_per_trial"]
    ceiling = plan["total_transition_ceiling"]
    budget = len(ALGORITHMS) * len(ARMS) * len(seeds) * steps
    if len(seeds) != 4 or len(set(seeds)) != 4 or budget != ceiling or not 0 < ceiling <= 262_144:
        raise ValueError("The experiment must use four matched seeds and respect the 262,144-transition ceiling")
    phases = reserved["stages"]
    historical_seeds = set(base["seeds"]).union(*(phases[stage]["seeds"]
                                                 for stage in ("screening", "promotion", "confirmation")))
    if historical_seeds.intersection(seeds):
        raise ValueError("Expected four fresh training seeds")
    nominal = base["outage"]["start_hour_local"]
    starts_by_arm = dict(zip(ARMS, ([nominal], plan["challenger_outage_start_hours_local"])))
    if starts_by_arm["randomized_evening"] != [nominal - 1, nominal, nominal + 1]:
        raise ValueError("Expected a symmetric three-hour window around the nominal evening start")
    base.update(timesteps=steps, validation_interval=steps, seeds=seeds)
    output = args.output.resolve()
    fingerprint = digest(PLAN)
    jobs = []
    for algorithm in ALGORITHMS:
        for arm, hours in starts_by_arm.items():
            for seed in seeds:
                protocol = {"stage": "randomized_evening_outage", "variant": arm,
                            "train_days": list(dates["train"]), "validation_days": list(dates["validation"]),
                            "outage_start_hours": hours, "search_plan_sha256": fingerprint}
                jobs.append((algorithm, arm, seed, base, reward, protocol, output / algorithm / arm / f"seed{seed}"))
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "manifest.json", {
        "plan_sha256": fingerprint, "input_sha256": input_checksums(), "dates": dates, "seeds": seeds,
        "config_sha256": {path.relative_to(ROOT).as_posix(): digest(path)
                          for path in (base_path, reward_path, ROOT / plan["baseline_protocol"],
                                       ROOT / plan["reserved_protocol"])},
        "reserved_scenario_manifest_sha256": digest(HISTORICAL_RESERVED / "scenario_manifest.json"),
        "checkpoint_sha256_before": protected, "budget": {"per_trial": steps, "per_algorithm_arm": len(seeds) * steps,
                                                          "trials": len(jobs), "ceiling": ceiling},
        "start_hours": starts_by_arm, "workers": args.jobs, "promotion": "manual",
    })
    print(f"Allocated {len(jobs)} trials × {steps:,} = {budget:,} transitions", flush=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = pd.DataFrame(pool.map(trial, jobs))
    reconcile(results.steps.sum(), budget, "completed transition allocation")
    results.to_csv(output / "results.csv", index=False)
    record_exposure(results, output, starts_by_arm)
    compare(results, shared["screening_gate"], output)
    summarize_pairs(output)
    compare_conditions(results, output)
    paired = pd.read_csv(output / "paired_screening_differences.csv")
    screening = pd.read_csv(output / "screening_gates.csv").set_index("algorithm")
    gates = []
    for algorithm in ALGORITHMS:
        validated = bool(screening.loc[algorithm, "eligible_for_extended_review"])
        delta = paired.loc[paired.algorithm.eq(algorithm), "validation_reward_per_hour"]
        row = {"algorithm": algorithm, "fresh_seed_validation_pass": validated,
               "physical_validation_pass": True, "fresh_seed_reward_wins": int(delta.gt(0).sum()),
               "reserved_evaluated": validated, "automatic_promotion": False,
               "confirmation_seed_count_pass": len(delta) >= len(phases["confirmation"]["seeds"])}
        if validated:
            row.update(evaluate_reserved(results.loc[results.algorithm.eq(algorithm)], dates["reserved"],
                                         reserved, reward, output, shared["screening_gate"]))
        row["all_promotion_gates_pass"] = validated and row["confirmation_seed_count_pass"] and all(row[key] for key in (
            "reserved_reward_pass", "reserved_reliability_pass", "reserved_wear_pass", "competitive_with_retained"))
        gates.append(row)
    pd.DataFrame(gates).to_csv(output / "promotion_gates.csv", index=False)
    after = protected_hashes()
    if protected != after:
        raise AssertionError("Protected checkpoints changed during this experiment")
    write_json(output / "completed.json", {"training_transitions": int(results.steps.sum()),
                                           "wall_seconds": perf_counter() - start,
                                           "checkpoint_sha256_after": after})


if __name__ == "__main__":
    main()
