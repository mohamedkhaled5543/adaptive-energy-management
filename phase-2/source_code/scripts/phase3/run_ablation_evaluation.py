"""Evaluate reward-ablation policies under the common original reward.

Ablation checkpoints were selected on validation under their own variant
reward, so their selection scores are not comparable. Here every ablation
policy is re-evaluated under the original reward on validation (for the
behavioural comparison) and once on test base/outage (reported, never used
for selection).
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from aem.rl.checkpoints import load_checkpoint
from aem.rl.environment import EnergyEnv
from aem.rl.evaluation import evaluate_policy
from aem.rl.rewards import Reward
from aem.scenarios import load_scenario
from dataclasses import replace
from run_improvement_evaluation import OUT, METRICS
from run_improvement_experiments import ABLATIONS


def main():
    reward = Reward.load()
    validation_base = load_scenario("base_validation")
    scenarios = {
        "base_validation": validation_base,
        "outage_validation": replace(validation_base, name="outage_validation",
                                     outage={"start_hour_local": 17, "duration_h": 4,
                                             "every_n_days": 1}),
        "base_test": load_scenario("base_test"),
        "outage_stress_test": load_scenario("outage_stress_test"),
    }
    rows = []
    for variant in ABLATIONS:
        for seed in (17, 29):
            path = OUT / f"ablation/{variant}/seed{seed}/checkpoints/double_dqn_seed{seed}.pt"
            model, meta = load_checkpoint(path)
            for scenario_name, scenario in scenarios.items():
                env = EnergyEnv(scenario, reward, full_blocks=True, outage_control="agent")
                _, totals = evaluate_policy(env, model)
                rows.append({"variant": variant, "seed": seed, "scenario": scenario_name,
                             "selected_step": meta["step"],
                             **{m: totals.get(m) for m in METRICS}})
            print(variant, seed, flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "ablation_evaluation_per_seed.csv", index=False)
    summary = (frame.groupby(["variant", "scenario"])
               .agg({m: ["mean", "std"] for m in METRICS}))
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary.reset_index().to_csv(OUT / "ablation_evaluation_summary.csv", index=False)
    print(frame.groupby(["variant", "scenario"])[
        ["reward_per_hour", "net_energy_cost_eur", "import_emissions_kg",
         "unmet_load_kwh", "battery_discharge_kwh"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
