"""Final test / robustness / generalization evaluation for the improvement round.

Selection is already frozen before this script runs: it only evaluates.
Controllers: original MAPPO & Double DQN (3 seeds, preserved checkpoints),
final MAPPO & Double DQN (5 seeds), idle, causal heuristic, and the labelled
information-advantaged self-consumption reference.
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from aem.config import deep_update
from aem.phase3.baselines import (CausalHeuristicController,
                                  evaluate_dispatch_controller,
                                  evaluate_self_consumption)
from aem.rl.checkpoints import load_checkpoint
from aem.rl.environment import EnergyEnv
from aem.rl.evaluation import evaluate_policy
from aem.rl.rewards import Reward
from aem.scenarios import load_scenario

OUT = ROOT / "artifacts/phase3/improvement"
ORIGINAL = ROOT / "artifacts/person2/gui_handoff/checkpoints"
METRICS = ("net_energy_cost_eur", "import_emissions_kg", "unmet_load_kwh",
           "outage_served_fraction", "served_energy_fraction", "energy_autarky",
           "battery_discharge_kwh", "battery_fade_kwh", "reward_per_hour",
           "pv_utilization_ratio", "grid_import_kwh", "grid_export_kwh")


def final_mappo_paths(package):
    paths = {}
    for seed in (17, 29, 43, 59, 71):
        for candidate in (OUT / "final/mappo" / f"seed{seed}",
                          OUT / "mappo_confirm" / package / f"seed{seed}"):
            checkpoint = candidate / "checkpoints" / f"mappo_seed{seed}.pt"
            if checkpoint.exists():
                paths[seed] = checkpoint
                break
    return paths


def controllers(package):
    learned = {
        "original_mappo": {s: ORIGINAL / f"mappo_seed{s}.pt" for s in (17, 29, 43)},
        "original_double_dqn": {s: ORIGINAL / f"double_dqn_seed{s}.pt" for s in (17, 29, 43)},
        "final_mappo": final_mappo_paths(package),
        "final_double_dqn": {**{s: ORIGINAL / f"double_dqn_seed{s}.pt" for s in (17, 29, 43)},
                             **{s: OUT / f"final/double_dqn/seed{s}/checkpoints/double_dqn_seed{s}.pt"
                                for s in (59, 71)}},
    }
    return {name: {seed: load_checkpoint(path)[0] for seed, path in seeds.items()
                   if Path(path).exists()}
            for name, seeds in learned.items()}


def random_outage_mask(seed, durations=(4,), start_range=(0, 20)):
    """Pre-registered seeded random outage schedule, one window per local day."""
    rng = np.random.default_rng(seed)
    schedule = {}

    def mask(index_utc):
        from aem.dataset import TZ
        local = index_utc.tz_convert(TZ)
        out = np.zeros(len(local), dtype=bool)
        for i, ts in enumerate(local):
            day = ts.strftime("%Y-%m-%d")
            if day not in schedule:
                schedule[day] = (int(rng.integers(start_range[0], start_range[1] + 1)),
                                 int(durations[rng.integers(0, len(durations))]))
            start, duration = schedule[day]
            out[i] = start <= ts.hour < start + duration
        return out

    return mask


def robustness_scenarios():
    base = load_scenario("base_test")
    outage = load_scenario("outage_stress_test")
    scenarios = [base, outage]
    for start in (0, 6, 12, 20):
        scenarios.append(replace(outage, name=f"outage_start{start:02d}_4h_test",
                                 outage={"start_hour_local": start, "duration_h": 4,
                                         "every_n_days": 1}))
    for duration in (1, 2, 8):
        scenarios.append(replace(outage, name=f"outage_17h_{duration}h_test",
                                 outage={"start_hour_local": 17, "duration_h": duration,
                                         "every_n_days": 1}))
    scenarios.append(replace(base, name="outage_random_start_4h_test",
                             outage_mask_fn=random_outage_mask(20261214, (4,))))
    scenarios.append(replace(base, name="outage_random_start_duration_test",
                             outage_mask_fn=random_outage_mask(20261215, (1, 2, 4, 8))))
    scenarios.append(replace(outage, name="outage_low_soc_test", initial_soc=0.20))
    scenarios.append(replace(outage, name="outage_high_soc_test", initial_soc=0.80))
    for name in ("battery_aged_test", "battery_reserve_test", "pv_low_test", "pv_high_test",
                 "load_high_test", "flat_tariff_test", "spot_export_test",
                 "price_volatility_test"):
        scenarios.append(load_scenario(name))
    scenarios.append(replace(base, name="load_low_test",
                             overrides=deep_update(base.overrides, {"demand": {"scale": 0.7}})))
    scenarios.append(replace(base, name="battery_small_test",
                             overrides=deep_update(base.overrides,
                                                   {"battery": {"usable_capacity_kwh": 6.75,
                                                                "max_charge_kw": 2.5,
                                                                "max_discharge_kw": 2.5}})))
    scenarios.append(replace(base, name="battery_large_test",
                             overrides=deep_update(base.overrides,
                                                   {"battery": {"usable_capacity_kwh": 20.0}})))
    scenarios.append(replace(outage, name="outage_battery_aged_low_pv_high_load_test",
                             initial_capacity_fraction=0.80,
                             overrides=deep_update(outage.overrides,
                                                   {"pv": {"scale": 0.5},
                                                    "demand": {"scale": 1.3}})))
    return scenarios


def evaluate_scenarios(scenarios, learned, reward, *, save_blocks_for=()):
    rows, block_tables = [], []
    heuristic = CausalHeuristicController()
    for scenario in scenarios:
        for name, seeds in learned.items():
            for seed, model in seeds.items():
                env = EnergyEnv(scenario, reward, full_blocks=True, outage_control="agent")
                blocks, totals = evaluate_policy(env, model)
                rows.append({"controller": name, "seed": seed, "scenario": scenario.name,
                             **{m: totals.get(m) for m in METRICS}, "hours": totals["hours"]})
                if scenario.name in save_blocks_for:
                    block_tables.append(blocks.assign(controller=name, seed=seed,
                                                      scenario=scenario.name))
        for name, evaluator in (("idle_reference", None),
                                ("causal_heuristic", "heuristic"),
                                ("self_consumption_reference", "self")):
            env = EnergyEnv(scenario, reward, full_blocks=True, outage_control="agent")
            if evaluator is None:
                blocks, totals = evaluate_policy(env, None)
            elif evaluator == "heuristic":
                blocks, totals = evaluate_dispatch_controller(env, heuristic)
            else:
                blocks, totals = evaluate_self_consumption(env)
            rows.append({"controller": name, "seed": None, "scenario": scenario.name,
                         **{m: totals.get(m) for m in METRICS}, "hours": totals["hours"]})
            if scenario.name in save_blocks_for:
                block_tables.append(blocks.assign(controller=name, seed=None,
                                                  scenario=scenario.name))
        print(f"evaluated {scenario.name}", flush=True)
    return pd.DataFrame(rows), (pd.concat(block_tables, ignore_index=True)
                                if block_tables else pd.DataFrame())


def summarize(frame):
    rows = []
    for (scenario, controller), group in frame.groupby(["scenario", "controller"]):
        row = {"scenario": scenario, "controller": controller, "runs": len(group)}
        for metric in METRICS:
            values = group[metric].dropna().to_numpy(dtype=float)
            if not len(values):
                continue
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            half = 1.96 * row[f"{metric}_sd"] / np.sqrt(len(values)) if len(values) > 1 else 0.0
            row[f"{metric}_ci95_low"] = row[f"{metric}_mean"] - half
            row[f"{metric}_ci95_high"] = row[f"{metric}_mean"] + half
        rows.append(row)
    return pd.DataFrame(rows)


def generalization_scenarios():
    """Zero-shot households residential3/6 built with the Phase 1 pipeline."""
    from aem.data.preprocess import build, write
    scenarios, meta = [], {}
    for household in ("DE_KN_residential3", "DE_KN_residential6"):
        directory = OUT / "generalization" / household
        if not (directory / "aem_hourly_dataset.csv").exists():
            result = build(household=household)
            write(result, directory)
            meta[household] = result.metadata
        else:
            meta[household] = json.loads((directory / "build_metadata.json").read_text())
        base = load_scenario("base_test")
        common = dict(dataset_path=directory / "aem_hourly_dataset.csv",
                      day_index_path=directory / "day_index.csv")
        scenarios.append(replace(base, name=f"{household}_base_test", **common))
        scenarios.append(replace(load_scenario("outage_stress_test"),
                                 name=f"{household}_outage_test", **common))
    (OUT / "generalization" / "household_metadata.json").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "generalization" / "household_metadata.json").write_text(
        json.dumps(meta, indent=2, default=str) + "\n")
    return scenarios


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mappo-package", required=True)
    parser.add_argument("--skip-generalization", action="store_true")
    args = parser.parse_args()
    reward = Reward.load()
    learned = controllers(args.mappo_package)
    for name, seeds in learned.items():
        print(name, sorted(seeds))
    scenarios = robustness_scenarios()
    frame, blocks = evaluate_scenarios(
        scenarios, learned, reward,
        save_blocks_for=("base_test", "outage_stress_test",
                         "outage_random_start_4h_test", "outage_random_start_duration_test"))
    frame.to_csv(OUT / "robustness_per_seed.csv", index=False)
    summarize(frame).to_csv(OUT / "robustness_summary.csv", index=False)
    blocks.to_csv(OUT / "key_scenario_blocks.csv", index=False)
    if not args.skip_generalization:
        gen_frame, _ = evaluate_scenarios(generalization_scenarios(), learned, reward)
        gen_frame.to_csv(OUT / "generalization_per_seed.csv", index=False)
        summarize(gen_frame).to_csv(OUT / "generalization_summary.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
