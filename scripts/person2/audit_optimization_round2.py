"""Reconcile historical KPI tables and replay the retained checkpoints."""
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from _common import ROOT, write_json
from evaluate_advanced_optimization import verify_physics
from aem.rl.checkpoints import load_checkpoint
from aem.rl.environment import EnergyEnv
from aem.rl.evaluation import heldout_scenarios, rollout
from aem.rl.rewards import Reward
from aem.rl.training import input_checksums

PERSON2 = ROOT / "artifacts/person2"
SELECTED = PERSON2 / "final_optimization"
HISTORICAL_RESERVED = PERSON2 / "advanced_optimization/run_2026-12-14/reserved_evaluation"
TOLERANCE = 1e-9


def reconcile(actual, expected, where):
    np.testing.assert_allclose(actual, expected, atol=TOLERANCE, rtol=0, err_msg=str(where))


def divide(numerator, denominator):
    return numerator / denominator.where(denominator > 0)


def physical_kpis(frame):
    """Rebuild KPIs from additive flows, ignoring the published KPI columns."""
    demand = frame.load_kwh
    pv = frame.pv_generation_kwh
    pv_supply = frame.pv_to_load_kwh + frame.battery_pv_to_load_kwh
    served = pv_supply + frame.grid_to_load_kwh + frame.battery_grid_to_load_kwh + frame.battery_unknown_to_load_kwh
    unmet = demand - served
    used = pv - frame.pv_curtailed_kwh
    for name, values in {"unmet_load_kwh": unmet, "pv_used_kwh": used, "load_served_kwh": served}.items():
        if not np.isfinite(values).all() or (values < -TOLERANCE).any():
            raise AssertionError(f"Invalid physical {name}")
        reconcile(frame[name], values, name)
    reconcile(frame.net_energy_cost_eur, frame.import_cost_eur - frame.export_revenue_eur, "net bill")
    reconcile(frame.pv_used_kwh + frame.grid_import_kwh + frame.battery_discharge_kwh,
              served + frame.battery_charge_kwh + frame.grid_export_kwh, "AC energy balance")
    utilization = divide(used, pv)
    if (utilization.dropna() > 1 + TOLERANCE).any():
        raise AssertionError("PV utilization exceeds one")
    return pd.DataFrame({
        "unmet_load_kwh": unmet, "pv_utilization_ratio": utilization,
        "energy_autarky": divide(pv_supply, demand), "served_energy_fraction": divide(served, demand),
    })


def hourly_totals(frame):
    physical_kpis(frame)
    reconcile(frame.pv_used_kwh, frame.pv_to_load_kwh + frame.pv_to_battery_kwh + frame.pv_to_grid_kwh,
              "PV sinks")
    reconcile(frame.import_cost_eur, frame.grid_import_kwh * frame.import_price_eur_per_kwh, "import debits")
    reconcile(frame.export_revenue_eur, frame.grid_export_kwh * frame.export_price_eur_per_kwh, "export credits")
    reconcile(frame.import_emissions_kg, frame.grid_import_kwh * frame.carbon_intensity_kg_per_kwh, "CO2")
    totals = frame.select_dtypes(include="number").sum().to_frame().T
    out = frame.loc[frame.grid_available.eq(0)]
    result = physical_kpis(totals).iloc[0].to_dict()
    result.update({key: float(totals.iloc[0][key]) for key in (
        "net_energy_cost_eur", "import_emissions_kg", "battery_fade_kwh", "battery_discharge_kwh",
    )})
    result.update(hours=len(frame), outage_hours=len(out),
                  outage_unmet_kwh=float(out.unmet_load_kwh.sum()),
                  outage_served_fraction=out.load_served_kwh.sum() / out.load_kwh.sum() if out.load_kwh.sum() else np.nan,
                  reward_per_hour=float(frame.reward.mean()))
    return result


def reconcile_tables(directory):
    seeds = pd.read_csv(directory / "seed_comparison.csv")
    learned = seeds.loc[seeds.seed.notna()].copy()
    metrics = ["unmet_load_kwh", "pv_utilization_ratio"]
    for frame in (seeds, pd.read_csv(HISTORICAL_RESERVED / "seed_kpis.csv")):
        rebuilt = physical_kpis(frame)
        reconcile(frame[rebuilt.columns], rebuilt, "published absolute KPIs")
    for algorithm in seeds.algorithm.unique():
        blocks = pd.read_csv(directory / f"{algorithm}_test_results.csv")
        rebuilt = physical_kpis(blocks)
        reconcile(blocks[rebuilt.columns], rebuilt, f"{algorithm} block KPIs")
        for identity, subset in blocks.groupby(["scenario", "seed"], dropna=False):
            scenario, seed = identity
            matching = seeds.seed.isna() if pd.isna(seed) else seeds.seed.eq(seed)
            expected = seeds.loc[seeds.algorithm.eq(algorithm) & seeds.scenario.eq(scenario) & matching]
            pooled = physical_kpis(subset.select_dtypes(include="number").sum().to_frame().T)
            reconcile(pooled[metrics], expected[metrics], f"pooled blocks {algorithm} {identity}")
    indexed = learned.set_index(["algorithm", "scenario", "seed"])
    reference = indexed.loc["mappo", metrics].sort_index()
    comparison = indexed.loc["double_dqn", metrics].sort_index()
    paired = comparison - reference
    stored = pd.read_csv(directory / "paired_seed_differences.csv").set_index(["scenario", "seed"])
    reconcile(paired, stored.loc[paired.index, metrics], "Double DQN minus MAPPO")
    means = paired.groupby("scenario").mean().add_suffix("_mean")
    summaries = pd.read_csv(directory / "paired_seed_summary.csv").set_index("scenario")
    reconcile(means, summaries.loc[means.index, means.columns], "means of paired deltas")
    reserved = pd.read_csv(HISTORICAL_RESERVED / "seed_kpis.csv")
    reserved = reserved.loc[reserved.condition.eq("joint_stress")].set_index(["controller", "seed"])
    reserved_pairs = pd.read_csv(HISTORICAL_RESERVED / "paired_seed_differences.csv").set_index(["algorithm", "seed"])
    for algorithm in ("double_dqn", "mappo"):
        keys = ["unmet_load_kwh", "outage_unmet_kwh"]
        delta = reserved.loc[f"finalist_{algorithm}", keys] - reserved.loc[f"control_{algorithm}", keys]
        reconcile(delta, reserved_pairs.loc[algorithm, keys].loc[delta.index], f"reserved {algorithm} deltas")
    return seeds, reference.add_prefix("mappo_").join(comparison.add_prefix("double_dqn_")).join(
        paired.add_prefix("double_dqn_minus_mappo_"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    directory = SELECTED / "evaluation"
    protocol = json.loads((directory / "evaluation_protocol.json").read_text(encoding="utf-8"))
    if protocol["input_sha256"] != input_checksums():
        raise ValueError("Current inputs differ from the retained benchmark")
    reward = Reward(**protocol["reward"])
    roster = json.loads((HISTORICAL_RESERVED / "frozen_roster.json").read_text(encoding="utf-8"))["checkpoints"]
    seeds, pairs = reconcile_tables(directory)
    pairs.to_csv(output / "signed_kpi_trace.csv")
    scenarios = {s.name: s for s in heldout_scenarios(all_heldout=True)}
    rows, demo_rows = [], []
    for algorithm in ("double_dqn", "mappo"):
        demo = pd.read_csv(SELECTED / "verification" / f"{algorithm}_seed17_demo.csv")
        demo_rows.append({"algorithm": algorithm, **hourly_totals(demo)})
        for seed in protocol["seeds"]:
            path = SELECTED / "checkpoints" / f"{algorithm}_seed{seed}.pt"
            frozen = next(row for row in roster if (row["controller"], row["seed"]) == (f"existing_{algorithm}", seed))
            if sha256(path.read_bytes()).hexdigest() != frozen["sha256"]:
                raise ValueError(f"Checkpoint hash differs from locked roster: {path}")
            model, metadata = load_checkpoint(path)
            if (metadata["algorithm"], metadata["seed"], metadata["reward_config"]) != (algorithm, seed, asdict(reward)):
                raise ValueError(f"Unexpected checkpoint metadata: {path}")
            for name in ("base_test", "outage_stress_test"):
                env = EnergyEnv(scenarios[name], reward, full_blocks=True, outage_control=protocol["outage_control"])
                frames = [rollout(env, start, model) for start in env.episodes]
                max_residual = max(verify_physics(frame, env.system_config) for frame in frames)
                observed = hourly_totals(pd.concat(frames, ignore_index=True))
                expected = seeds.loc[seeds.algorithm.eq(algorithm) & seeds.seed.eq(seed) & seeds.scenario.eq(name)]
                reconcile(list(observed.values()), expected[list(observed)].iloc[0], (algorithm, seed, name))
                rows.append({"algorithm": algorithm, "seed": seed, "scenario": name,
                             "max_physical_residual_kwh": max_residual, **observed})
                print(f"Replayed {algorithm}/{seed}/{name}: {observed['hours']} h", flush=True)
    pd.DataFrame(rows).to_csv(output / "baseline_hourly_replay.csv", index=False)
    pd.DataFrame(demo_rows).to_csv(output / "historical_demo_kpis.csv", index=False)
    write_json(output / "audit_pass.json", {"input_sha256": input_checksums(),
                                           "replayed_hours": sum(row["hours"] for row in rows),
                                           "max_physical_residual_kwh": max(row["max_physical_residual_kwh"] for row in rows)})


if __name__ == "__main__":
    main()
