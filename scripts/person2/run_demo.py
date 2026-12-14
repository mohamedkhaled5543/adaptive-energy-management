"""Play one real-data test block with a trained policy and print joint decisions."""
import argparse
from pathlib import Path

import numpy as np
import torch

from _common import ARTIFACT_PATH
from aem.rl.actions import action_label
from aem.rl.checkpoints import ALGORITHMS, load_checkpoint
from aem.rl.environment import EnergyEnv
from aem.rl.evaluation import rollout, summarize
from aem.rl.rewards import Reward
from aem.rl.training import HISTORICAL_ARTIFACT_PATH
from aem.simulator import OUTAGE_CONTROL_MODES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=tuple(ALGORITHMS), default="mappo")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--historical", action="store_true", help="Load the original Phase 2 checkpoint")
    parser.add_argument("--outage-control", choices=OUTAGE_CONTROL_MODES,
                        help="Override the checkpoint's configured outage control")
    parser.add_argument("--scenario", choices=("outage_stress_test", "base_test"), default="outage_stress_test")
    parser.add_argument("--start")
    parser.add_argument("--all-hours", action="store_true")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    artifacts = HISTORICAL_ARTIFACT_PATH if args.historical else ARTIFACT_PATH
    path = args.checkpoint or artifacts / "checkpoints" / f"{args.algorithm}_seed{args.seed}.pt"
    model, metadata = load_checkpoint(path)
    mode = args.outage_control or metadata["config"].get("outage_control")
    env = EnergyEnv(args.scenario, Reward(**metadata["reward_config"]), full_blocks=True, outage_control=mode)
    start = args.start or next(iter(env.episodes))
    frame = rollout(env, start, model)
    outage = frame["grid_available"] == 0
    print(f"{metadata['algorithm']} | seed {metadata['seed']} | checkpoint step {metadata['step']} |"
          f" {args.scenario} | {start} | {len(frame)} hours")
    if args.scenario == "outage_stress_test":
        print("Synthetic outage schedule: 17:00-21:00 Europe/Berlin each day.")
        print(f"Outage battery control: {env.outage_control}")
    visible = frame if args.all_hours else frame.loc[outage | (np.arange(len(frame)) < 5)]
    for row in visible.itertuples():
        print(
            f"{row.timestamp_utc.isoformat()} | {'outage' if not row.grid_available else 'grid up'} | "
            f"joint ({row.battery_action}, {row.grid_action}) | "
            f"battery {action_label('battery', row.battery_action)} | grid {action_label('grid', row.grid_action)} | "
            f"battery kW {row.battery_power_requested_kw:+.2f} -> {row.battery_power_applied_kw:+.2f} | "
            f"SOC {row.soc_before:.1%} -> {row.soc_after:.1%} | "
            f"grid in/out {row.grid_import_kwh:.3f}/{row.grid_export_kwh:.3f} kWh | "
            f"battery to load PV/grid/unknown {row.battery_pv_to_load_kwh:.3f}/"
            f"{row.battery_grid_to_load_kwh:.3f}/{row.battery_unknown_to_load_kwh:.3f} kWh | "
            f"cost EUR {row.net_energy_cost_eur:+.3f} | CO2 {row.import_emissions_kg:.3f} kg | "
            f"unmet {row.unmet_load_kwh:.3f} kWh | reward {row.reward:+.3f} | {row.notes}"
        )
    report = summarize(frame, env.system_config.battery)
    for metric in ("cumulative_reward", "net_energy_cost_eur", "import_emissions_kg",
                   "unmet_load_kwh", "served_energy_fraction", "outage_hours", "outage_unmet_kwh",
                   "energy_autarky", "grid_dependency_ratio", "unknown_origin_demand_fraction"):
        print(f"{metric}: {report[metric]:.6g}")
    if args.csv is not None:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
