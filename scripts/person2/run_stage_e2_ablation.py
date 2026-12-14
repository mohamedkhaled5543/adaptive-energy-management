"""Run the four-way reserve/recovery factorial on the unchanged development panel."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from _common import ROOT, write_json
from audit_optimization_round2 import SELECTED, reconcile
from run_model_excellence_pilot import hashes, panel_hours
from run_stage_e_fallback import episode, make_panel, verify_stage_c, STAGE_C
from aem.config import load_yaml
from aem.rl.checkpoints import load_checkpoint
from aem.rl.reserve_recovery import ReserveRecovery
from aem.rl.reserve_recovery_ablation import RecoveryOnly, ReserveOnly
from aem.rl.rewards import Reward
from aem.rl.training import input_checksums

PLAN = ROOT / "configs/person2/model_excellence/stage_e2_ablation.yaml"
ARMS = ("original", "reserve_only", "recovery_only", "combined")
FACTORIES = {"reserve_only": ReserveOnly, "recovery_only": RecoveryOnly, "combined": ReserveRecovery}


def run_snapshot(job):
    algorithm, seed, policy_config, fallback_plan, thresholds, output = job
    torch.set_num_threads(1)
    model, metadata = load_checkpoint(SELECTED / "checkpoints" / f"{algorithm}_seed{seed}.pt")
    reward = Reward.load()
    if ((metadata["algorithm"], metadata["seed"]) != (algorithm, seed) or metadata["reward_config"] != asdict(reward)
            or metadata["experiment"]["input_sha256"] != input_checksums()):
        raise AssertionError("Selected checkpoint identity, reward or input provenance disagrees")
    panel, _ = make_panel(policy_config, reward, fallback_plan)
    totals, traces = [], []
    for env in panel:
        for block_index, start in enumerate(env.episodes):
            match = set()
            order = ARMS[block_index % len(ARMS):] + ARMS[:block_index % len(ARMS)]
            for arm in order:
                kwargs = {"guard_factory": FACTORIES[arm]} if arm in FACTORIES else {}
                frame, metrics = episode(env, start, model, "original" if arm == "original" else "fallback",
                                         thresholds, **kwargs)
                labels = {"algorithm": algorithm, "seed": seed, "arm": arm, "condition": env.scenario.name,
                          "block": start}
                totals.append({**labels, **metrics})
                traces.append(frame.assign(**labels))
                match.add(metrics["matched_digest"])
            if len(match) != 1:
                raise AssertionError("Ablation arms saw different exogenous trajectories or opening states")
    pd.concat(traces, ignore_index=True).to_csv(output / "hourly" / f"{algorithm}_seed{seed}.csv.gz", index=False)
    print(f"{algorithm} seed {seed}: {sum(row['hours'] for row in totals):,} controller-hours", flush=True)
    return totals


def compare_historical_arms(blocks, historical):
    keys = ["algorithm", "seed", "condition", "block", "arm"]
    metrics = ["hours", "outage_load_kwh", "outage_unmet_kwh", "net_energy_cost_eur", "import_emissions_kg",
               "battery_fade_kwh", "battery_throughput_kwh", "reward_per_hour", "intervention", "no_effect_intervention"]
    current = blocks.loc[blocks.arm.isin(("original", "combined"))].set_index(keys).sort_index()
    prior = historical.assign(arm=historical.arm.replace({"fallback": "combined"})).set_index(keys).sort_index()
    if not prior.index.equals(current.index) or not prior.matched_digest.equals(current.matched_digest):
        raise AssertionError("Original and combined episode identities differ from Stage E")
    reconcile(current[metrics], prior[metrics], "original and combined Stage E control outcomes")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=4)
    args = parser.parse_args()
    from summarize_stage_e2_ablation import summarize

    started = perf_counter()
    plan = load_yaml(PLAN)
    if tuple(plan["arms"]) != ARMS:
        raise ValueError("Expected the frozen four-way ablation")
    fallback_plan_path = ROOT / plan["fallback_plan"]
    fallback_plan = load_yaml(fallback_plan_path)
    stage_c = load_yaml(ROOT / fallback_plan["stage_c_plan"])
    pilot = load_yaml(ROOT / stage_c["pilot_config"])
    policy_config = load_yaml(ROOT / pilot["base_config"])
    historical = ROOT / plan["previous_run"]
    previous = json.loads((historical / "manifest.json").read_text(encoding="utf-8"))
    protected = hashes()
    panel, thresholds = make_panel(policy_config, Reward.load(), fallback_plan)
    episode_panel = {env.scenario.name: [list(item) for item in env.episodes.items()] for env in panel}
    if (previous["protected_sha256_before"] != protected or previous["plan"] != fallback_plan
            or previous["episode_panel"] != episode_panel
            or [previous["reserve_soc"], previous["recovery_release_soc"]] != list(thresholds)
            or input_checksums() != json.loads((STAGE_C / "manifest.json").read_text(encoding="utf-8"))["data_sha256"]):
        raise AssertionError("The development protocol differs from Stage E")
    files = [PLAN, fallback_plan_path, ROOT / pilot["reward_config"], ROOT / pilot["base_config"],
             ROOT / "src/aem/rl/reserve_recovery.py", ROOT / "src/aem/rl/reserve_recovery_ablation.py"]
    frozen = {path.relative_to(ROOT).as_posix(): digest(path) for path in files}
    if frozen[pilot["reward_config"]] != previous["reward_sha256"]:
        raise ValueError("Evaluation reward differs from Stage E")
    output = args.output.resolve()
    (output / "hourly").mkdir(parents=True, exist_ok=False)
    roster = previous["roster"]
    if len(roster) != 6 or {tuple(item) for item in roster} != {
        (algorithm, seed) for algorithm in ("mappo", "double_dqn") for seed in (17, 29, 43)
    }:
        raise ValueError("Expected all six selected snapshots")
    budget = panel_hours(panel) * len(roster) * len(ARMS)
    write_json(output / "manifest.json", {
        "plan": plan, "episode_panel": episode_panel, "roster": roster, "reserve_soc": thresholds[0],
        "recovery_release_soc": thresholds[1], "controller_hour_budget": budget, "workers": args.jobs,
        "protected_sha256_before": protected, "frozen_sha256_before": frozen,
        "training_transitions": 0, "reserved_rollout_hours": 0,
    })
    try:
        jobs = [(algorithm, seed, policy_config, fallback_plan, thresholds, output) for algorithm, seed in roster]
        rows = []
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            for result in as_completed([pool.submit(run_snapshot, job) for job in jobs]):
                rows.extend(result.result())
        blocks = pd.DataFrame(rows).sort_values(["algorithm", "seed", "condition", "block", "arm"])
        reconcile(blocks.hours.sum(), budget, "completed four-arm controller-hours")
        verify_stage_c(blocks, pd.read_csv(STAGE_C / "episode_metrics.csv"))
        compare_historical_arms(blocks, pd.read_csv(historical / "episode_metrics.csv"))
        blocks.to_csv(output / "episode_metrics.csv", index=False)
        summarize(blocks, output, plan, historical)
        write_json(output / "completed.json", {
            "controller_hours": int(blocks.hours.sum()), "elapsed_seconds": perf_counter() - started,
            "max_physical_residual_kwh": float(blocks.max_physical_residual.max()),
            "training_transitions": 0, "reserved_rollout_hours": 0, "previous_controls_reproduced": True,
        })
    finally:
        after = hashes()
        after_files = {key: digest(ROOT / key) for key in frozen}
        if after != protected or after_files != frozen:
            raise AssertionError("Protected checkpoints or frozen inputs changed")
        write_json(output / "protected_sha256_after.json", after)
        write_json(output / "frozen_sha256_after.json", after_files)


if __name__ == "__main__":
    main()
