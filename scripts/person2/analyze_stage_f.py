"""Offline development-only comparisons and Pareto analysis from Stages C and E2."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import ROOT, write_json
from audit_optimization_round2 import reconcile
from run_model_excellence_pilot import hashes
from summarize_stage_c import bootstrap_indices, confidence
from aem.config import load_system_config
from aem.rl.rewards import DEFAULT_REWARD_PATH

ARTIFACTS = ROOT / "artifacts/person2/model_excellence"
STAGE_C = ARTIFACTS / "stage_c_benchmark_2026-12-14"
STAGE_E2 = ARTIFACTS / "stage_e2_ablation_2026-12-14"
COMMON = ("connected", "evening", "development")
WINTER = "winter_late_development"
TRADITIONAL = ("rule", "mpc", "mpc_wear2", "mpc_wear5")
ARMS = ("original", "reserve_only", "recovery_only", "combined")
IDENTITY = ["candidate", "snapshot", "condition", "block"]
EPS = 1e-9
STYLE_LABEL = {
    "rule": "SOC-reserve rule", "mpc": "Causal MPC", "mpc_wear2": "MPC, 2× wear",
    "mpc_wear5": "MPC, 5× wear",
    **{f"{family}_{arm}": f"{label}, {arm.replace('_', ' ')}"
       for family, label in (("mappo", "MAPPO"), ("double_dqn", "Double DQN")) for arm in ARMS},
}
FLOWS = [
    "hours", "net_energy_cost_eur", "import_emissions_kg", "unmet_load_kwh", "outage_load_kwh",
    "outage_served_kwh", "battery_fade_kwh", "battery_charge_kwh", "battery_discharge_kwh",
    "battery_throughput_kwh", "pv_used_kwh", "pv_generation_kwh", "pv_origin_load_kwh", "load_kwh",
    "connected_fade_kwh", "outage_fade_kwh", "outage_deficit_with_discharge_available",
    "idle_with_discharge_available", "idle_available_service_kwh", "decision_seconds",
]
METRICS = [
    "net_energy_cost_eur", "import_emissions_kg", "outage_coverage", "unmet_load_kwh", "battery_fade_kwh",
    "battery_throughput_kwh", "pv_utilization", "energy_autarky",
]
FRONTS = {
    "cost_reliability": ["net_energy_cost_eur", "unmet_load_kwh"],
    "fade_reliability": ["battery_fade_kwh", "unmet_load_kwh"],
    "cost_emissions": ["net_energy_cost_eur", "import_emissions_kg"],
    "risk_cost_carbon_wear": ["net_energy_cost_eur", "import_emissions_kg", "unmet_load_kwh", "battery_fade_kwh"],
    "overall": ["net_energy_cost_eur", "import_emissions_kg", "unmet_load_kwh", "battery_fade_kwh",
                "battery_throughput_kwh", "pv_utilization", "energy_autarky"],
}
MAXIMIZE = {"pv_utilization", "energy_autarky"}


def hourly_records():
    fields = ["condition", "block", "timestamp_utc", "grid_available", "pv_available_kwh", "soc_before",
              "battery_energy_before_kwh", "battery_capacity_before_kwh", "battery_action", "decision_seconds",
              "net_energy_cost_eur", "import_emissions_kg", "unmet_load_kwh", "load_served_kwh",
              "load_kwh", "battery_fade_kwh", "battery_charge_kwh", "battery_discharge_kwh",
              "pv_used_kwh", "pv_generation_kwh", "pv_to_load_kwh", "battery_pv_to_load_kwh",
              "battery_power_applied_kw", "battery_violation", "grid_violation", "command_infeasible"]
    traces = []
    for name in TRADITIONAL:
        frame = pd.read_csv(STAGE_C / "hourly" / f"{name}.csv.gz", usecols=fields)
        traces.append(frame.assign(candidate=name, snapshot=name))
    extra = ["algorithm", "seed", "arm", "intervention", "reason", "no_effect_intervention",
             "same_state_unguarded_applied_kw"]
    for path in sorted((STAGE_E2 / "hourly").glob("*.csv.gz")):
        frame = pd.read_csv(path, usecols=[*fields, *extra])
        traces.append(frame.assign(candidate=frame.algorithm + "_" + frame.arm, snapshot=path.name.split(".")[0]))
    raw = pd.concat(traces, ignore_index=True)
    if raw.duplicated([*IDENTITY, "timestamp_utc"]).any():
        raise AssertionError("Duplicate hourly observations for a saved policy trajectory")
    if set(raw.condition) != {*COMMON, WINTER} or raw[["battery_violation", "grid_violation",
                                                       "command_infeasible"]].to_numpy().any():
        raise AssertionError("Unexpected conditions or physical failures in saved development data")
    return raw


def episode_rows(raw):
    out = raw.grid_available.eq(0)
    plant = load_system_config()
    battery = plant.battery
    capa = raw.battery_capacity_before_kwh
    floor = capa * battery.soc_min
    stored = np.maximum(floor, raw.battery_energy_before_kwh * (1 - battery.self_discharge_per_hour) ** plant.step_hours)
    available = np.minimum.reduce([
        np.maximum(raw.load_kwh - raw.pv_available_kwh, 0.0),
        np.full(len(raw), battery.max_discharge_kw * plant.step_hours),
        (stored - floor) * battery.discharge_efficiency,
        (capa - battery.retirement_capacity_kwh).clip(lower=0) / battery.fade_kwh_per_kwh_throughput,
    ])
    can_serve = out & (available > EPS)
    idle = can_serve & raw.battery_action.eq(2)
    detailed = raw.assign(
        hours=1, outage_load_kwh=raw.load_kwh.where(out, 0.0), outage_served_kwh=raw.load_served_kwh.where(out, 0.0),
        battery_throughput_kwh=raw.battery_charge_kwh + raw.battery_discharge_kwh,
        pv_origin_load_kwh=raw.pv_to_load_kwh + raw.battery_pv_to_load_kwh,
        connected_fade_kwh=raw.battery_fade_kwh.where(~out, 0.0), outage_fade_kwh=raw.battery_fade_kwh.where(out, 0.0),
        outage_deficit_with_discharge_available=can_serve, idle_with_discharge_available=idle,
        idle_available_service_kwh=np.where(idle, available, 0.0),
    )
    return detailed.groupby(IDENTITY)[FLOWS].sum(), detailed


def verify_pairing(episodes):
    c = pd.read_csv(STAGE_C / "episode_metrics.csv")
    e = pd.read_csv(STAGE_E2 / "episode_metrics.csv")
    c = c.loc[c.controller.isin(TRADITIONAL)].assign(candidate=lambda x: x.controller, snapshot=lambda x: x.controller)
    e = e.assign(candidate=e.algorithm + "_" + e.arm, snapshot=e.algorithm + "_seed" + e.seed.astype(str))
    manifest = pd.concat([c, e], ignore_index=True).set_index(IDENTITY).sort_index()
    if not episodes.index.equals(manifest.index):
        raise AssertionError("Saved raw and episode rosters disagree")
    common = manifest.loc[manifest.index.get_level_values("condition").isin(COMMON)]
    winter = manifest.loc[manifest.index.get_level_values("condition") == WINTER]
    for cohort, expected in ((common, 28), (winter, 24)):
        fingerprints = cohort.matched_digest.unstack(["candidate", "snapshot"])
        if fingerprints.shape[1] != expected or fingerprints.isna().any().any() or not fingerprints.nunique(axis=1).eq(1).all():
            raise AssertionError("Candidate calendar, initial inventory or exogenous records differ")
    fields = ["hours", "net_energy_cost_eur", "import_emissions_kg", "unmet_load_kwh",
              "battery_fade_kwh", "battery_discharge_kwh", "outage_load_kwh", "outage_served_kwh"]
    reconcile(episodes[fields], manifest[fields], "Stage F hourly-to-episode accounting")
    metrics = ratios(episodes)
    for new, old in (("pv_utilization", "pv_utilization_ratio"), ("energy_autarky", "energy_autarky")):
        reconcile(metrics[new], manifest[old], old)


def ratios(rows):
    result = rows.copy()
    for key, numerator, denominator in (
        ("outage_coverage", "outage_served_kwh", "outage_load_kwh"),
        ("pv_utilization", "pv_used_kwh", "pv_generation_kwh"),
        ("energy_autarky", "pv_origin_load_kwh", "load_kwh"),
    ):
        result[key] = rows[numerator].div(rows[denominator].where(rows[denominator] > 0))
    return result


def cohort_panels(episodes):
    labels = episodes.index.get_level_values("condition")
    return {"common": episodes.loc[labels.isin(COMMON)], "winter_late": episodes.loc[labels == WINTER]}


def pareto(values):
    """Return the pairwise strict dominance relation in minimization coordinates."""
    left = values[..., :, None, :]
    right = values[..., None, :, :]
    return np.all(left <= right + EPS, axis=-1) & np.any(left < right - EPS, axis=-1)


def objective_array(frame, keys):
    return frame[keys].to_numpy() * [-1 if name in MAXIMIZE else 1 for name in keys]


def front_tables(cohort, pooled, sampled):
    rows, pairs = [], []
    names = list(pooled.index)
    for label, keys in FRONTS.items():
        relation = pareto(objective_array(pooled, keys))
        boot = pareto(np.stack([objective_array(sampled[name], keys) for name in names], axis=1))
        support = boot.mean(axis=0)
        for j, name in enumerate(names):
            dominators = [names[i] for i in np.flatnonzero(relation[:, j])]
            rows.append({"cohort": cohort, "front": label, "candidate": name, "non_dominated": not dominators,
                         "dominated_by": "|".join(dominators),
                         "bootstrap_front_fraction": float((~boot[:, :, j].any(axis=1)).mean())})
            for i in np.flatnonzero(relation[:, j]):
                pairs.append({"cohort": cohort, "front": label, "dominator": names[i], "dominated": name,
                              "bootstrap_dominance_fraction": support[i, j]})
    return rows, pairs


def compare(episodes, output):
    summaries, comparisons, fronts, dominance, seed_tables, worst = [], [], [], [], [], []
    rng = np.random.default_rng(2026121505)
    for cohort, panel in cohort_panels(episodes).items():
        seed = ratios(panel.groupby(["candidate", "snapshot"])[FLOWS].sum()).reset_index()
        seed_tables.append(seed.assign(cohort=cohort))
        condition = panel.groupby(["candidate", "condition", "block"])[FLOWS].mean()
        by_block = condition.groupby(["candidate", "block"])[FLOWS].sum()
        groups = {name: value.droplevel("candidate").sort_index() for name, value in by_block.groupby(level=0)}
        calendar = next(iter(groups.values())).index
        if any(not group.index.equals(calendar) for group in groups.values()):
            raise AssertionError("Missing matched calendar blocks")
        draws = bootstrap_indices(calendar, 10000, rng)
        counts = np.zeros((len(draws), len(calendar)))
        np.add.at(counts, (np.arange(len(draws))[:, None], draws), 1)
        sampled = {name: ratios(pd.DataFrame(counts @ rows.to_numpy(), columns=FLOWS)) for name, rows in groups.items()}
        pooled = ratios(by_block.groupby(level="candidate").sum())
        block_ratios = {name: ratios(rows) for name, rows in groups.items()}
        per_seed_sd = seed.groupby("candidate")[METRICS].std(ddof=1)
        for name in pooled.index:
            entry = {"cohort": cohort, "candidate": name, "calendar_blocks": len(calendar), **pooled.loc[name].to_dict()}
            for key in METRICS:
                entry[f"{key}_block_mean"] = block_ratios[name][key].mean()
                entry[f"{key}_block_sd"] = block_ratios[name][key].std(ddof=1)
                entry[f"{key}_seed_sd"] = per_seed_sd.loc[name, key]
                entry[f"{key}_ci95_low"], entry[f"{key}_ci95_high"] = confidence(sampled[name][key])
            summaries.append(entry)
        for reference, challenger in combinations(pooled.index, 2):
            for key in METRICS:
                low, high = confidence(sampled[challenger][key] - sampled[reference][key])
                block_delta = block_ratios[challenger][key] - block_ratios[reference][key]
                comparisons.append({"cohort": cohort, "reference": reference, "challenger": challenger, "metric": key,
                                    "delta": pooled.loc[challenger, key] - pooled.loc[reference, key],
                                    "block_mean_delta": block_delta.mean(), "block_delta_sd": block_delta.std(ddof=1),
                                    "paired_blocks": int(block_delta.count()), "ci95_low": low, "ci95_high": high})
        labels, matrix = front_tables(cohort, pooled, sampled)
        fronts.extend(labels)
        dominance.extend(matrix)
        for scope, frame in (("snapshot_episode", ratios(panel).reset_index()),
                             ("roster_condition", ratios(condition.groupby(["candidate", "condition"]).sum()).reset_index())):
            fields = ["candidate", "snapshot"] if scope == "snapshot_episode" else ["candidate"]
            for identity, group in frame.groupby(fields):
                outage = group.loc[group.outage_load_kwh.gt(0)]
                for key, worst_idx in (
                    ("lowest_coverage", outage.outage_coverage.idxmin()),
                    ("largest_unmet_load", outage.unmet_load_kwh.idxmax()),
                    ("highest_cost", group.net_energy_cost_eur.idxmax()),
                    ("largest_fade", group.battery_fade_kwh.idxmax()),
                ):
                    worst.append({"cohort": cohort, "scope": scope, "criterion": key, **frame.loc[worst_idx].to_dict()})
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / "candidate_metrics.csv", index=False)
    pd.DataFrame(comparisons).to_csv(output / "paired_comparisons.csv", index=False)
    pd.concat(seed_tables, ignore_index=True).to_csv(output / "seed_metrics.csv", index=False)
    pd.DataFrame(worst).to_csv(output / "worst_cases.csv", index=False)
    fronts = pd.DataFrame(fronts)
    fronts.to_csv(output / "pareto_membership.csv", index=False)
    pd.DataFrame(dominance).to_csv(output / "pareto_dominance.csv", index=False)
    return summary, fronts


def efficiency(raw, output):
    records = []
    for cohort, subset in (("common", raw.loc[raw.condition.isin(COMMON)]),
                           ("winter_late", raw.loc[raw.condition.eq(WINTER)])):
        rl = subset.loc[subset.arm.notna()].copy()
        rl["abs_power_change_kw"] = (rl.battery_power_applied_kw - rl.same_state_unguarded_applied_kw).abs()
        for (algorithm, arm, snapshot), group in rl.groupby(["algorithm", "arm", "snapshot"]):
            changed = group.loc[group.intervention.eq(True)]
            no_effect = changed.no_effect_intervention.eq(True)
            records.append({"cohort": cohort, "algorithm": algorithm, "arm": arm, "snapshot": snapshot,
                            "hours": len(group), "interventions": len(changed), "no_effect": int(no_effect.sum()),
                            "effective": int((~no_effect).sum()), "abs_applied_power_change_kw_sum": changed.abs_power_change_kw.sum(),
                            "connected_only_interventions": int(changed.condition.eq("connected").sum()),
                            "reserve_interventions": int(changed.reason.eq("reserve_protection").sum()),
                            "recovery_interventions": int(changed.reason.isin(["pv_recovery", "grid_recovery"]).sum())})
    table = pd.DataFrame(records)
    key = ["cohort", "algorithm", "arm"]
    total = table.groupby(key).sum(numeric_only=True)
    total["activation_ratio"] = total.interventions / total.hours
    total["effective_ratio"] = total.effective / total.interventions.where(total.interventions > 0)
    total["mean_abs_applied_kw_change_per_effective"] = (
        total.abs_applied_power_change_kw_sum / total.effective.where(total.effective > 0))
    total.to_csv(output / "intervention_efficiency.csv")
    table.to_csv(output / "seed_intervention_efficiency.csv", index=False)
    policy = raw.loc[raw.algorithm.eq("mappo") & raw.outage_deficit_with_discharge_available].copy()
    policy["soc_band"] = pd.cut(policy.soc_before, [-EPS, 0.35, 0.5, 1 + EPS],
                               labels=["below_35", "35_to_50", "above_50"], right=False)
    for cols, name in ((["arm", "snapshot", "condition"], "mappo_island_idle_by_seed.csv"),
                       (["arm", "condition", "soc_band"], "mappo_island_idle_by_soc.csv")):
        result = policy.groupby(cols, observed=True).agg(
            eligible_hours=("idle_with_discharge_available", "size"),
            idle_hours=("idle_with_discharge_available", "sum"),
            one_hour_service_bound_sum_kwh=("idle_available_service_kwh", "sum"),
        )
        result["idle_fraction"] = result.idle_hours / result.eligible_hours
        result.to_csv(output / name)


def figures(summary, fronts, output):
    folder = output / "figures"
    folder.mkdir(exist_ok=True)
    palette = plt.get_cmap("tab20").colors
    color_order = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 1, 3]
    colors = dict(zip(sorted(STYLE_LABEL), (palette[i] for i in color_order)))
    axes = {
        "cost_reliability": ("Net operating bill (€)", "Unmet outage demand (kWh)"),
        "fade_reliability": ("Battery fade (kWh)", "Unmet outage demand (kWh)"),
        "cost_emissions": ("Net operating bill (€)", "Imported CO₂ (kg)"),
    }
    for cohort, rows in summary.groupby("cohort"):
        rows = rows.set_index("candidate")
        for name, (xlabel, ylabel) in axes.items():
            keys = FRONTS[name]
            status = fronts.loc[fronts.cohort.eq(cohort) & fronts.front.eq(name)].set_index("candidate")
            visible_front = rows.loc[status.non_dominated]
            fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
            ax.plot(*visible_front.sort_values(keys[0])[keys].to_numpy().T, color="#7d8993", alpha=.6, zorder=1)
            for candidate, row in rows.iterrows():
                ax.scatter(row[keys[0]], row[keys[1]], marker="o" if status.loc[candidate, "non_dominated"] else "x",
                           color=colors[candidate], label=STYLE_LABEL[candidate], zorder=2)
            ax.set(xlabel=xlabel, ylabel=ylabel)
            ax.grid(alpha=.2)
            ax.legend(loc="center left", bbox_to_anchor=(1.0, .5), fontsize=8)
            fig.savefig(folder / f"{cohort}_{name}.png", dpi=165)
            plt.close(fig)
        selected = fronts.loc[fronts.cohort.eq(cohort) & fronts.front.eq("overall")].sort_values(
            "bootstrap_front_fraction")
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        ax.barh([STYLE_LABEL[name] for name in selected.candidate], 100 * selected.bootstrap_front_fraction,
                color=["#236e87" if item else "#929ca2" for item in selected.non_dominated])
        ax.set(xlabel="Seven-objective Pareto membership across bootstrap draws (%)", xlim=(0, 100))
        fig.savefig(folder / f"{cohort}_overall.png", dpi=165)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    started = perf_counter()
    before = hashes()
    reward = sha256(DEFAULT_REWARD_PATH.read_bytes()).hexdigest()
    for source in (STAGE_C, STAGE_E2):
        historical = json.loads((source / "protected_sha256_after.json").read_text(encoding="utf-8"))
        if before != historical:
            raise ValueError(f"Checkpoint hashes disagree with {source.name}")
    previous = json.loads((STAGE_E2 / "frozen_sha256_after.json").read_text(encoding="utf-8"))
    if reward != previous[DEFAULT_REWARD_PATH.relative_to(ROOT).as_posix()]:
        raise ValueError("The evaluation reward no longer matches Stage E2")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "manifest.json", {
        "sources": [str(STAGE_C.relative_to(ROOT)), str(STAGE_E2.relative_to(ROOT))],
        "common_conditions": COMMON, "winter_condition": WINTER, "bootstrap_seed": 2026121505,
        "bootstrap_replicates": 10000, "pareto_objectives": FRONTS,
        "balanced_display_rule": "within one coverage percentage point of the common-cohort leader, then minimum operating cost",
        "protected_sha256_before": before, "reward_sha256": reward, "new_simulation_hours": 0, "training_transitions": 0,
    })
    raw = hourly_records()
    episodes, detailed = episode_rows(raw)
    verify_pairing(episodes)
    ratios(episodes).to_csv(output / "matched_episode_metrics.csv")
    summary, fronts = compare(episodes, output)
    efficiency(detailed, output)
    figures(summary, fronts, output)
    after = hashes()
    if before != after or reward != sha256(DEFAULT_REWARD_PATH.read_bytes()).hexdigest():
        raise AssertionError("Protected checkpoints or rewards changed")
    write_json(output / "completed.json", {
        "elapsed_seconds": perf_counter() - started, "saved_hourly_records": len(raw),
        "protected_checkpoint_count": len(after), "protected_sha256_after": after,
        "new_simulation_hours": 0, "training_transitions": 0,
    })


if __name__ == "__main__":
    main()
