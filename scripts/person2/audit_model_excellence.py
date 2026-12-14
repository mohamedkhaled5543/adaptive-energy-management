"""Inventory frozen models and summarize existing evidence without training or retuning."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from _common import ROOT, write_json
from audit_optimization_round2 import HISTORICAL_RESERVED, PERSON2, SELECTED, reconcile, reconcile_tables
from run_randomized_evening_outage import ALGORITHMS, digest, protected_hashes
from aem.config import PROCESSED_DATASET
from aem.dataset import load_day_index
from aem.rl.checkpoints import load_checkpoint
from aem.rl.training import input_checksums
from aem.scenarios import load_scenario

ROUND2 = PERSON2 / "optimization_round2"
SEEDS = (17, 29, 43)
METRICS = ("reward_per_hour", "net_energy_cost_eur", "import_emissions_kg", "outage_unmet_kwh",
           "outage_served_fraction", "battery_fade_kwh", "pv_curtailed_kwh")


def inventory(output):
    checkpoints = []
    for relative, expected in protected_hashes().items():
        role = "phase2_archive" if "PHASE2_ORIGINAL_BACKUP" in relative else "selected"
        checkpoints.append((role, ROOT / relative, expected))
    seen = set()
    for stage in ("smoke", "screening", "randomized_evening_outage"):
        directory = ROUND2 / f"{stage}_2026-12-14"
        results = pd.read_csv(directory / "results.csv")
        if results.duplicated(["algorithm", "variant", "seed"]).any():
            raise ValueError(f"Duplicate experiment checkpoint rows: {stage}")
        for row in results.itertuples():
            path = directory / row.algorithm / row.variant / f"seed{row.seed}/checkpoints/{row.algorithm}_seed{row.seed}.pt"
            seen.add(path)
            checkpoints.append((f"round2_{stage}", path, row.checkpoint_sha256))
    if seen != set(ROUND2.rglob("*.pt")):
        raise ValueError("The Round 2 checkpoint inventory differs from its logged experiment roster")
    torch.set_num_threads(1)
    rows = []
    for role, path, expected in checkpoints:
        actual = digest(path)
        if actual != expected:
            raise AssertionError(f"Checkpoint hash mismatch: {path}")
        _, metadata = load_checkpoint(path)
        identity = (metadata["algorithm"], metadata["seed"], metadata["step"])
        if path.name != f"{identity[0]}_seed{identity[1]}.pt":
            raise AssertionError(f"Checkpoint name and payload disagree: {path}")
        if role == "selected" and metadata["experiment"]["input_sha256"] != input_checksums():
            raise AssertionError(f"Selected checkpoint inputs differ: {path}")
        rows.append(dict(role=role, path=path.relative_to(ROOT).as_posix(), sha256=actual,
                         algorithm=identity[0], training_seed=identity[1], step=identity[2]))
    pd.DataFrame(rows).to_csv(output / "checkpoint_inventory.csv", index=False)
    return len(rows)


def log_diagnostics(output):
    logs = SELECTED / "training_logs"
    records = []
    for algorithm in ALGORITHMS:
        runs = pd.read_csv(logs / f"{algorithm}_runs.csv").set_index("seed")
        for seed in SEEDS:
            prefix = logs / f"{algorithm}_seed{seed}"
            validation, episodes, updates, actions = (
                pd.read_csv(f"{prefix}_{kind}.csv") for kind in ("validation", "episodes", "updates", "actions")
            )
            complete = episodes.loc[episodes.complete]
            first, last = complete.head(50), complete.tail(50)
            scores = validation.selection_score
            reconcile(scores.max(), runs.loc[seed, "validation_score"], (algorithm, seed, "best validation"))
            if validation.loc[scores.idxmax(), "step"] != runs.loc[seed, "selected_step"]:
                raise AssertionError(f"Checkpoint step disagrees with the logs: {algorithm}/{seed}")
            proposed = actions.loc[actions.channel.eq("battery")]
            outage = proposed.loc[proposed.grid_status.eq("outage"), "steps"].sum()
            row = {"algorithm": algorithm, "seed": seed, "transitions": int(runs.loc[seed, "steps"]),
                   "runtime_seconds": runs.loc[seed, "runtime_seconds"],
                   "validation_first": scores.iloc[0], "validation_last": scores.iloc[-1],
                   "validation_best": scores.max(), "validation_best_step": runs.loc[seed, "selected_step"],
                   "training_first50_reward_hour": first.reward.sum() / first.hours.sum(),
                   "training_last50_reward_hour": last.reward.sum() / last.hours.sum(),
                   "training_outage_fraction": outage / proposed.steps.sum()}
            keys = (("battery_entropy", "grid_entropy", "policy_loss", "value_loss", "gradient_norm")
                    if algorithm == "mappo" else
                    ("epsilon", "replay_size", "battery_td_abs_mean", "grid_td_abs_mean",
                     "battery_gradient_norm", "grid_gradient_norm"))
            for key in keys:
                row[f"{key}_first"], row[f"{key}_last"] = updates[key].iloc[[0, -1]]
                row[f"{key}_peak"] = updates[key].max()
            records.append(row)
    pd.DataFrame(records).to_csv(output / "retained_training_diagnostics.csv", index=False)


def baseline_summary(output):
    benchmark, signed = reconcile_tables(SELECTED / "evaluation")
    signed.to_csv(output / "historical_signed_kpi_trace.csv")
    historical_reserved = pd.read_csv(HISTORICAL_RESERVED / "seed_kpis.csv")
    panels = {
        "historical_seasonal": benchmark.loc[benchmark.scenario.isin(["base_test", "outage_stress_test"])]
        .rename(columns={"scenario": "condition", "algorithm": "controller"}),
        "historical_reserved": historical_reserved.loc[
            historical_reserved.controller.isin(["idle", "existing_mappo", "existing_double_dqn"])
            & historical_reserved.condition.isin(["connected", "joint_stress"])
        ],
    }
    records = []
    for panel, frame in panels.items():
        for (condition, controller), group in frame.groupby(["condition", "controller"]):
            for metric in METRICS:
                values = group[metric].dropna()
                if values.empty:
                    continue
                n = len(values)
                mean, sd = values.mean(), values.std(ddof=1)
                halfwidth = 4.30265273 * sd / n**0.5 if n == 3 else float("nan")
                records.append(dict(panel=panel, condition=condition, controller=controller, metric=metric,
                                    n=n, mean=mean, sample_sd=sd, ci95_low=mean-halfwidth, ci95_high=mean+halfwidth))
    pd.DataFrame(records).to_csv(output / "historical_baseline_statistics.csv", index=False)


def audit_calendar(output):
    day_index = load_day_index().set_index("local_date")
    dates = {role: set(load_scenario(f"base_{role}").days()) for role in ("train", "validation", "test")}
    if sum(map(len, dates.values())) != len(set.union(*dates.values())):
        raise AssertionError("Seasonal roles overlap")
    records = []
    for role, eligible in dates.items():
        for block in load_scenario(f"base_{role}").contiguous_blocks():
            rows = day_index.loc[list(block)]
            records.append({"role": role, "start_date": block[0], "end_date": block[-1],
                            "days": len(block), "hours": int(rows.n_hours.sum()),
                            "interpolated_hours": int(rows.interpolated_hours.sum())})
        if sum(row["days"] for row in records if row["role"] == role) != len(eligible):
            raise AssertionError(f"Block inventory lost dates: {role}")
    pd.DataFrame(records).to_csv(output / "calendar_blocks.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    previous = json.loads((ROUND2 / "audit_2026-12-14/audit_pass.json").read_text(encoding="utf-8"))
    if previous["input_sha256"] != input_checksums():
        raise ValueError("Current simulator inputs differ from the independent physical replay")
    raw_inputs = json.loads(PROCESSED_DATASET.with_name("build_metadata.json").read_text(encoding="utf-8"))
    raw_digests = {path: digest(ROOT / path) for path in raw_inputs["inputs_sha256"]}
    if raw_digests != raw_inputs["inputs_sha256"]:
        raise ValueError("Raw data differ from fingerprints recorded when the dataset was built")
    count = inventory(output)
    audit_calendar(output)
    log_diagnostics(output)
    baseline_summary(output)
    write_json(output / "audit_summary.json", {
        "verified_checkpoint_count": count, "raw_data_sha256": raw_digests,
        "input_sha256": input_checksums(), "prior_replay_hours": previous["replayed_hours"],
        "prior_replay_max_physical_residual_kwh": previous["max_physical_residual_kwh"],
        "training_transitions_launched": 0, "new_reserved_rollout_hours": 0,
    })
    print(f"Audited {count} checkpoint hashes and payloads, matched KPI records, dates, and training logs.")


if __name__ == "__main__":
    main()
