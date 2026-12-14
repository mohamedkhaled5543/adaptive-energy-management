"""Open the reserved condition panel after freezing confirmation checkpoints."""
import argparse
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from _common import ROOT, write_json
from aem.config import load_yaml
from aem.rl.advanced_protocol import date_partitions, reserved_panel
from aem.rl.checkpoints import load_checkpoint
from aem.rl.environment import EnergyEnv
from aem.rl.evaluation import rollout, summarize
from aem.rl.rewards import Reward
from aem.rl.training import input_checksums

PLAN = ROOT / "configs/person2/advanced_optimization_search.yaml"
ALGORITHMS = ("mappo", "double_dqn")
METRICS = [
    "reward_per_hour", "net_energy_cost_eur", "cost_with_capacity_loss_value_eur",
    "cost_with_replacement_over_lifetime_throughput_eur", "import_emissions_kg", "unmet_load_kwh",
    "served_energy_fraction", "energy_autarky", "grid_dependency_ratio", "battery_discharge_kwh",
    "battery_fade_kwh", "outage_unmet_kwh", "outage_served_fraction",
    "outage_battery_discharge_kwh", "import_cost_eur", "export_revenue_eur",
]


def sign_flip_p(deltas):
    """One-sided exact paired sign-flip test, conditional on sign exchangeability."""
    values = np.asarray(deltas, dtype=float)
    if values.ndim != 1 or not 1 <= len(values) <= 16 or not np.isfinite(values).all():
        raise ValueError("Expected a small finite vector of seed-paired differences")
    permutations = np.asarray(list(product((-1.0, 1.0), repeat=len(values))))
    return float(np.mean(permutations @ values >= values.sum() - 1e-12))


def verify_physics(frame, config):
    battery, grid, dt = config.battery, config.grid, config.step_hours
    charge = frame["battery_charge_kwh"]
    discharge = frame["battery_discharge_kwh"]
    imported = frame["grid_import_kwh"]
    exported = frame["grid_export_kwh"]
    out = frame["grid_available"].eq(0)
    eps = 1e-9
    soc = frame["soc_after"]
    capacity = frame["battery_capacity_kwh"]
    energy = frame["battery_energy_after_kwh"]
    origins = [frame[f"battery_{origin}_stored_kwh"] for origin in ("pv", "grid", "unknown")]
    losses = [frame[f"battery_{origin}_loss_kwh"] for origin in ("pv", "grid", "unknown")]
    previous_energy = frame["battery_energy_before_kwh"]
    storage_residual = ((energy - previous_energy) -
                        (charge - discharge - frame["battery_conversion_loss_kwh"]
                         - frame["battery_self_discharge_kwh"])).abs().max()
    source_residual = (sum(origins) - energy).abs().max()
    source_loss_residual = (sum(losses) - frame["battery_self_discharge_kwh"]
                            - frame["battery_conversion_loss_kwh"]).abs().max()
    if not (capacity.gt(0).all() and soc.between(battery.soc_min - eps, battery.soc_max + eps).all()
            and capacity.diff().dropna().le(eps).all() and frame["battery_fade_kwh"].ge(-eps).all()
            and charge.between(0, battery.max_charge_kw * dt + eps).all()
            and discharge.between(0, battery.max_discharge_kw * dt + eps).all()
            and not ((charge > eps) & (discharge > eps)).any()
            and not ((imported > eps) & (exported > eps)).any()
            and imported.between(0, grid.import_limit_kw * dt + eps).all()
            and exported.between(0, grid.export_limit_kw * dt + eps).all()
            and imported[out].abs().le(eps).all() and exported[out].abs().le(eps).all()
            and frame["balance_residual_kwh"].abs().le(eps).all()
            and max(storage_residual, source_residual, source_loss_residual) <= eps
            and all(origin.ge(-eps).all() for origin in origins)):
        raise AssertionError("Physical audit failed on the reserved panel")
    return float(max(storage_residual, source_residual, source_loss_residual,
                     frame["balance_residual_kwh"].abs().max()))


def evaluate(model, panel, reward):
    groups = {}
    audits = []
    for condition, env in panel:
        for start in env.episodes:
            frame = rollout(env, start, model)
            residual = verify_physics(frame, env.system_config)
            groups.setdefault(condition, []).append(frame)
            audits.append({"condition": condition, "start": start, "hours": len(frame), "residual": residual})
    battery = panel[0][1].system_config.battery
    summaries = {condition: summarize(pd.concat(frames, ignore_index=True), battery, include_billing=True)
                 for condition, frames in groups.items()}
    summaries["joint_stress"] = summarize(pd.concat(groups["low_soc"] + groups["high_soc"], ignore_index=True),
                                          battery, include_billing=True)
    return summaries, audits


def make_models(root, existing, seeds):
    yield "idle", None, None, None
    for algorithm in ALGORITHMS:
        for seed in (17, 29, 43):
            yield f"existing_{algorithm}", algorithm, seed, existing / "checkpoints" / f"{algorithm}_seed{seed}.pt"
        for label in ("control", "finalist"):
            for seed in seeds:
                yield (f"{label}_{algorithm}", algorithm, seed,
                       root / "confirmation" / algorithm / label / f"seed{seed}" / "checkpoints" /
                       f"{algorithm}_seed{seed}.pt")


def confirmation(results, validation, promotion, plan):
    rows, differences = [], []
    tolerance = plan["confirmation_gate"]["max_outage_served_fraction_drop_per_seed"]
    significance = plan["confirmation_gate"]["one_sided_p_threshold_per_algorithm"]
    for algorithm in ALGORITHMS:
        dev = promotion[algorithm]
        val = validation[(validation.algorithm == algorithm) & (validation.variant == "finalist")].iloc[0]
        heldout = results[results.condition == "joint_stress"]
        control = heldout[heldout.controller == f"control_{algorithm}"].set_index("seed")
        challenger = heldout[heldout.controller == f"finalist_{algorithm}"].set_index("seed")
        historical = heldout[heldout.controller == f"existing_{algorithm}"]
        if not control.index.equals(challenger.index) or len(challenger) != 8:
            raise AssertionError("Confirmation must use eight matched fresh training seeds")
        delta = challenger[METRICS] - control[METRICS]
        p_value = sign_flip_p(delta.reward_per_hour)
        mean = float(delta.reward_per_hour.mean())
        sd = float(delta.reward_per_hour.std(ddof=1))
        margin = 2.364624251 * sd / np.sqrt(len(delta))
        differences.extend({"algorithm": algorithm, "seed": int(seed), **row.to_dict()}
                           for seed, row in delta.iterrows())
        gate = {
            "development_pass": bool(dev["development_guard_pass"] and dev["mean_reward_delta"] > 0),
            "fresh_validation_pass": bool(val.reliability_pass and val.all_checkpoint_guards_pass
                                         and val.mean_reward_delta > 0),
            "reserved_reward_pass": bool(mean > 0 and p_value < significance),
            "reserved_reliability_pass": bool(delta.outage_unmet_kwh.mean() <= 1e-9
                                              and delta.outage_served_fraction.min() >= -tolerance),
            "competitive_with_archived": bool(challenger.reward_per_hour.mean() >= historical.reward_per_hour.mean()
                                             and challenger.outage_unmet_kwh.mean() <= historical.outage_unmet_kwh.mean()),
        }
        rows.append({"algorithm": algorithm, "paired_seeds": len(delta), **gate,
                     "promote": all(gate.values()),
                     "validation_delta_reward_per_hour": float(val.mean_reward_delta),
                     "reward_delta_mean": mean, "reward_delta_sd": sd,
                     "reward_delta_ci95_low": mean - margin, "reward_delta_ci95_high": mean + margin,
                     "sign_flip_p_one_sided": p_value,
                     "outage_unmet_delta_kwh": float(delta.outage_unmet_kwh.mean()),
                     "worst_outage_served_delta": float(delta.outage_served_fraction.min()),
                     "archived_comparison_delta_reward": float(challenger.reward_per_hour.mean()
                                                               - historical.reward_per_hour.mean()),
                     "archived_comparison_delta_unmet_kwh": float(challenger.outage_unmet_kwh.mean()
                                                                  - historical.outage_unmet_kwh.mean())})
    return pd.DataFrame(rows), pd.DataFrame(differences)


def paired_kpi_summary(results):
    """Describe paired fresh-seed differences for every fixed condition."""
    rows = []
    for condition, subset in results.groupby("condition"):
        for algorithm in ALGORITHMS:
            reference = subset[subset.controller == f"control_{algorithm}"].set_index("seed")[METRICS]
            finalist = subset[subset.controller == f"finalist_{algorithm}"].set_index("seed")[METRICS]
            if not reference.index.equals(finalist.index):
                raise ValueError(f"Unmatched evaluation pairs: {algorithm}, {condition}")
            delta = finalist - reference
            for key in METRICS:
                values = delta[key].dropna()
                rows.append({"condition": condition, "algorithm": algorithm, "metric": key,
                             "pairs": int(values.size), "mean": values.mean() if len(values) else None,
                             "sample_sd": values.std(ddof=1) if len(values) > 1 else None})
    return pd.DataFrame(rows)


def plots(aggregate, results, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ("idle", "existing_mappo", "control_mappo", "finalist_mappo",
             "existing_double_dqn", "control_double_dqn", "finalist_double_dqn")
    labels = ["Idle", "Archived PPO", "Refit PPO", "PPO challenger",
              "Archived DDQN", "Refit DDQN", "DDQN challenger"]
    colors = ("#757f88", "#b3bfd0", "#6983ab", "#345c91", "#aed0c7", "#5c9b8b", "#18745e")
    stress = aggregate[aggregate.condition == "joint_stress"].set_index("controller").loc[list(order)]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.5), layout="constrained")
    for ax, key, title in zip(axes, ("outage_unmet_kwh", "reward_per_hour"),
                              ("Unmet outage demand (kWh)", "Greedy reward per hour")):
        z = np.arange(len(order))
        ax.bar(z, stress[f"{key}_mean"], color=colors)
        for index, controller in enumerate(order):
            observations = results.loc[(results.condition == "joint_stress") &
                                       (results.controller == controller), key]
            ax.scatter(index + np.linspace(-.12, .12, len(observations)), observations,
                       s=18, color="#242d35", edgecolors="white", linewidth=.4, zorder=3)
        ax.set_title(title)
        ax.set_xticks(z, labels, rotation=31, ha="right")
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.suptitle("Reserved combined stresses | points are independent training seeds")
    fig.savefig(output / "reserved_comparison.png", dpi=175)
    plt.close(fig)


def validation_curves(root, output, common_step):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2), layout="constrained")
    for ax, algorithm in zip(axes, ALGORITHMS):
        for variant, color in (("control", "#657489"), ("finalist", "#18745e")):
            records = pd.concat([
                pd.read_csv(path) for path in sorted(
                    (root / "confirmation" / algorithm / variant).glob("seed*/training_logs/*_validation.csv")
                )
            ])
            for _, seed in records.groupby("seed"):
                ax.plot(seed.step, seed.selection_score, color=color, alpha=0.22, linewidth=1)
            comparable = records[records.step.le(common_step)].groupby("step").selection_score
            mean = comparable.mean()
            ax.plot(mean.index, mean, color=color, marker="o", label=f"{variant} mean, common budget")
        ax.axvline(common_step, color="#555555", linestyle=":", linewidth=1)
        ax.set(title={"mappo": "MAPPO", "double_dqn": "Independent Double DQN"}[algorithm],
               xlabel="Training transitions", ylabel="Validation reward per hour")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle("Fresh-seed validation | thin traces retain individual stopping times")
    fig.savefig(output / "validation_curves.png", dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Completed optimization run directory")
    parser.add_argument("--baseline", type=Path, default=ROOT / "artifacts/person2/final_optimization")
    args = parser.parse_args()
    root = args.output.resolve()
    output = root / "reserved_evaluation"
    plan = load_yaml(PLAN)
    inputs = input_checksums()
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest["input_sha256"] != inputs or manifest["plan_sha256"] != sha256(PLAN.read_bytes()).hexdigest():
        raise ValueError("Plan or dataset differs from the training manifest")
    records = [pd.read_csv(root / stage / "stage_summary.csv") for stage in ("screening", "promotion", "confirmation")]
    actual_steps = sum(int(frame.steps.sum()) for frame in records)
    if actual_steps > manifest["total_ceiling"]:
        raise AssertionError("Training exceeded its ceiling")
    seeds = plan["stages"]["confirmation"]["seeds"]
    final = records[-1]
    if len(final) != 4 * len(seeds) or set(final.seed) != set(seeds):
        raise ValueError("The preregistered confirmation roster is incomplete")
    promotion = json.loads((root / "promotion/decisions.json").read_text(encoding="utf-8"))
    roster = list(make_models(root, args.baseline, seeds))
    reward = Reward.load()
    output.mkdir(exist_ok=False)
    evidence = [{"controller": name, "seed": seed, "checkpoint": str(path) if path else None,
                 "sha256": sha256(path.read_bytes()).hexdigest() if path else None}
                for name, _, seed, path in roster]
    write_json(output / "frozen_roster.json", {"checkpoints": evidence, "promotion": promotion,
                                              "actual_training_transitions": actual_steps})
    dates = date_partitions(plan)
    scenarios = reserved_panel(dates["reserved"], plan["reserved_synthetic_profile"])
    panel = [(condition, EnergyEnv(scenario, reward, full_blocks=True, outage_control="agent"))
             for condition, scenario in scenarios]
    write_json(output / "scenario_manifest.json", [
        {"condition": condition, "name": item.name, "dates": item.days(), "initial_soc": item.initial_soc,
         "capacity_fraction": item.initial_capacity_fraction, "overrides": item.overrides, "outage": item.outage}
        for condition, item in scenarios
    ])
    torch.set_num_threads(1)
    evaluations, physical = [], []
    for name, algorithm, seed, path in roster:
        model, metadata = load_checkpoint(path) if path else (None, None)
        if metadata and (metadata["algorithm"] != algorithm or metadata["seed"] != seed
                         or metadata["reward_config"] != asdict(reward)
                         or metadata["experiment"]["input_sha256"] != inputs
                         or metadata["experiment"]["outage_control"] != "agent"):
            raise ValueError(f"Checkpoint incompatible with locked benchmark: {path}")
        metrics, checks = evaluate(model, panel, reward)
        evaluations.extend({"controller": name, "seed": seed, "condition": condition, **values}
                           for condition, values in metrics.items())
        physical.extend({"controller": name, "seed": seed, **row} for row in checks)
        print(f"{name} seed={seed} reserved reward/h={metrics['joint_stress']['reward_per_hour']:.5f} "
              f"unmet={metrics['joint_stress']['outage_unmet_kwh']:.3f} kWh", flush=True)

    results = pd.DataFrame(evaluations)
    results.to_csv(output / "seed_kpis.csv", index=False)
    aggregate = results.groupby(["condition", "controller"])[METRICS].agg(["mean", "std"])
    aggregate.columns = [f"{metric}_{'sd' if stat == 'std' else stat}" for metric, stat in aggregate.columns]
    aggregate = aggregate.reset_index()
    aggregate.to_csv(output / "aggregate_kpis.csv", index=False)
    gate, paired = confirmation(results, pd.read_csv(root / "confirmation/validation_ranking.csv"), promotion, plan)
    gate.to_csv(output / "confirmation_gates.csv", index=False)
    paired.to_csv(output / "paired_seed_differences.csv", index=False)
    paired_kpi_summary(results).to_csv(output / "paired_kpi_summary.csv", index=False)
    pd.DataFrame(physical).to_csv(output / "physical_audit.csv", index=False)
    plots(aggregate, results, output)
    validation_curves(root, output, plan["stages"]["confirmation"]["earliest_stop"])
    print(gate.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
