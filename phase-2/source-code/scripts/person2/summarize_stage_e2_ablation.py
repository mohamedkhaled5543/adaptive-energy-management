"""Paired estimates and prior-regression traces for the four-way development ablation."""
import argparse
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aem.dataset import TZ
from run_stage_e2_ablation import ARMS
from summarize_stage_c import bootstrap_indices, confidence
from summarize_stage_e_fallback import ADDITIVE, PAIR_METRICS, metrics

ENDPOINTS = [*PAIR_METRICS, "intervention", "effective_intervention", "no_effect_intervention",
             "missed_opportunity"]


def with_efficiency(frame):
    result = metrics(frame)
    result["effective_intervention"] = result.intervention - result.no_effect_intervention
    return result


def paired_results(blocks, output, plan):
    rng = np.random.default_rng(plan["bootstrap_seed"])
    absolute, differences = [], []
    panels = [("all", blocks), *blocks.groupby("condition", sort=False)]
    for scope, panel in panels:
        seed_rows = [(family, str(seed), subset) for (family, seed), subset in panel.groupby(["algorithm", "seed"])]
        family_rows = [(family, "fixed_roster_mean", subset.groupby(["arm", "block"])[ADDITIVE].sum().div(3)
                        .reset_index()) for family, subset in panel.groupby("algorithm")]
        for algorithm, seed, subset in [*seed_rows, *family_rows]:
            arms = {arm: rows.groupby("block")[ADDITIVE].sum().sort_index() for arm, rows in subset.groupby("arm")}
            indices = arms["original"].index
            if any(not value.index.equals(indices) for value in arms.values()):
                raise ValueError("Ablation inference requires identical calendar blocks")
            draws = bootstrap_indices(indices, plan["bootstrap_replicates"], rng)
            pooled, sampled, per_block = {}, {}, {}
            for arm in ARMS:
                rows = arms[arm]
                pooled[arm] = with_efficiency(rows.sum().to_frame().T).iloc[0]
                per_block[arm] = with_efficiency(rows)
                sampled[arm] = with_efficiency(pd.DataFrame(rows.to_numpy()[draws].sum(axis=1), columns=ADDITIVE))
                absolute.append({"scope": scope, "algorithm": algorithm, "seed": seed, "arm": arm,
                                 "blocks": len(indices), **pooled[arm].to_dict()})
            for key in ENDPOINTS:
                for reference, challenger in combinations(ARMS, 2):
                    low, high = confidence(sampled[challenger][key] - sampled[reference][key])
                    local = per_block[challenger][key] - per_block[reference][key]
                    differences.append({"scope": scope, "algorithm": algorithm, "seed": seed, "metric": key,
                                        "contrast": f"{challenger}_minus_{reference}",
                                        "paired_blocks": int(local.count()), "delta": pooled[challenger][key] - pooled[reference][key],
                                        "block_mean_delta": local.mean(), "block_delta_sd": local.std(),
                                        "ci95_low": low, "ci95_high": high})
                weights = np.array([1, -1, -1, 1])
                delta = sum(weight * pooled[arm][key] for arm, weight in zip(ARMS, weights))
                low, high = confidence(sum(weight * sampled[arm][key] for arm, weight in zip(ARMS, weights)))
                local = sum(weight * per_block[arm][key] for arm, weight in zip(ARMS, weights))
                differences.append({"scope": scope, "algorithm": algorithm, "seed": seed, "metric": key,
                                    "contrast": "combined_minus_reserve_minus_recovery_plus_original",
                                    "paired_blocks": int(local.count()), "delta": delta, "block_mean_delta": local.mean(),
                                    "block_delta_sd": local.std(), "ci95_low": low, "ci95_high": high})
    table = pd.DataFrame(absolute)
    table.to_csv(output / "arm_metrics.csv", index=False)
    pd.DataFrame(differences).to_csv(output / "paired_factorial_differences.csv", index=False)
    return table


def hourly_results(output, historical, plan, blocks):
    cols = ["algorithm", "seed", "arm", "condition", "block", "reason", "intervention", "no_effect_intervention",
            "decision_seconds", "timestamp_utc", "grid_available", "soc_before", "soc_after", "grid_action",
            "battery_action", "battery_power_requested_kw", "battery_power_applied_kw", "battery_charge_kwh",
            "battery_discharge_kwh", "unmet_load_kwh", "load_kwh", "pv_generation_kwh"]
    raw = pd.concat([pd.read_csv(p, usecols=cols) for p in sorted((output / "hourly").glob("*.csv.gz"))],
                    ignore_index=True)
    efficiency = raw.loc[raw.intervention].groupby(["algorithm", "seed", "arm", "condition", "reason"])
    efficiency = efficiency.agg(changes=("intervention", "size"), no_effect=("no_effect_intervention", "sum"))
    efficiency["effective"] = efficiency.changes - efficiency.no_effect
    efficiency.to_csv(output / "intervention_efficiency.csv")
    raw.groupby(["algorithm", "seed", "arm"]).decision_seconds.agg(
        mean_ms=lambda v: 1000 * v.mean(), p95_ms=lambda v: 1000 * v.quantile(.95),
        max_ms=lambda v: 1000 * v.max()).to_csv(output / "latency.csv")

    key = ["algorithm", "seed", "condition", "block"]
    previous = pd.read_csv(historical / "paired_episode_differences.csv")
    prior_regressions = previous.loc[
        previous.delta_unmet_load_kwh.gt(plan["prior_regression_minimum_kwh"]), key + ["delta_unmet_load_kwh"]
    ].rename(columns={"delta_unmet_load_kwh": "historical_combined_delta_kwh"})
    records = raw.merge(prior_regressions, on=key, validate="many_to_one")
    records["timestamp_local"] = pd.to_datetime(records.timestamp_utc, utc=True).dt.tz_convert(TZ)
    original = records.loc[records.arm.eq("original"), [*key, "timestamp_utc", "unmet_load_kwh", "soc_before"]]
    records = records.merge(original.rename(columns={"unmet_load_kwh": "original_unmet_kwh",
                                                       "soc_before": "original_soc_before"}),
                            on=[*key, "timestamp_utc"], validate="many_to_one")
    records["delta_unmet_kwh"] = records.unmet_load_kwh - records.original_unmet_kwh
    records.to_csv(output / "prior_regressions_hourly.csv", index=False)
    summary = with_efficiency(blocks).merge(prior_regressions, on=key, validate="many_to_one")
    reference = summary.loc[summary.arm.eq("original"), [*key, "unmet_load_kwh"]]
    summary = summary.merge(reference.rename(columns={"unmet_load_kwh": "original_unmet_load_kwh"}),
                            on=key, validate="many_to_one")
    summary["delta_unmet_kwh"] = summary.unmet_load_kwh - summary.original_unmet_load_kwh
    summary.to_csv(output / "prior_regressions_by_arm.csv", index=False)
    episode_comparison = with_efficiency(blocks).copy()
    original_blocks = episode_comparison.loc[episode_comparison.arm.eq("original"), [*key, "unmet_load_kwh"]]
    episode_comparison = episode_comparison.merge(
        original_blocks.rename(columns={"unmet_load_kwh": "original_unmet_load_kwh"}),
        on=key, validate="many_to_one")
    episode_comparison["delta_unmet_vs_original_kwh"] = (
        episode_comparison.unmet_load_kwh - episode_comparison.original_unmet_load_kwh)
    episode_comparison.to_csv(output / "paired_episodes.csv", index=False)
    return records


def figures(output, totals, regressions):
    folder = output / "figures"
    folder.mkdir(exist_ok=True)
    labels = ["Original", "Reserve only", "Recovery only", "Combined"]
    pooled = totals.loc[totals.scope.eq("all") & totals.seed.ne("fixed_roster_mean")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
    for (algorithm, seed), group in pooled.groupby(["algorithm", "seed"]):
        firm = group.set_index("arm").loc[list(ARMS)]
        for ax, column, y_label, factor in (
            (axes[0], "coverage", "Outage coverage (%)", 100),
            (axes[1], "battery_fade_kwh", "Battery capacity fade (kWh)", 1),
        ):
            ax.plot(labels, firm[column] * factor, marker="o", label=f"{algorithm.upper()} {seed}")
            ax.set_ylabel(y_label)
            ax.tick_params(axis="x", rotation=15)
            ax.grid(axis="y", alpha=.25)
    axes[1].legend(fontsize=8)
    fig.savefig(folder / "coverage_and_fade_by_seed.png", dpi=160)
    plt.close(fig)

    groups = regressions.groupby(["algorithm", "seed", "condition", "block"])
    fig, axes = plt.subplots(len(groups), 1, figsize=(11, 9), layout="constrained", squeeze=False)
    for ax, ((algorithm, seed, condition, block), rows) in zip(axes.ravel(), groups):
        for arm, part in rows.groupby("arm", sort=False):
            ax.step(part.timestamp_local, 100 * part.soc_before, where="post", label=arm.replace("_", " "))
            if arm == "original":
                for time in part.loc[part.grid_available.eq(0), "timestamp_local"]:
                    ax.axvspan(time, time + pd.Timedelta(hours=1), color="#a4abb5", alpha=.16)
        ax.set_title(f"{algorithm.upper()} {seed} · {condition} · {block}")
        ax.set_ylabel("Opening SOC (%)")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %H:%M", tz=TZ))
    axes[0, 0].legend(loc="upper right", fontsize=8)
    fig.savefig(folder / "prior_regression_soc.png", dpi=160)
    plt.close(fig)


def summarize(blocks, output, plan, historical):
    totals = paired_results(blocks, output, plan)
    regressions = hourly_results(output, historical, plan, blocks)
    figures(output, totals, regressions)


def finish_saved(output):
    """Complete figure generation after validated rollouts without executing policies."""
    from _common import ROOT, write_json
    from run_model_excellence_pilot import hashes
    from run_stage_e2_ablation import digest

    started = perf_counter()
    source = output / "manifest.json"
    manifest = json.loads(source.read_text(encoding="utf-8"))
    protected = json.loads((output / "protected_sha256_after.json").read_text(encoding="utf-8"))
    frozen = json.loads((output / "frozen_sha256_after.json").read_text(encoding="utf-8"))
    if protected != manifest["protected_sha256_before"] or protected != hashes() or (
        frozen != manifest["frozen_sha256_before"] or any(digest(ROOT / path) != value for path, value in frozen.items())
    ):
        raise ValueError("Protected checkpoints or frozen input changed")
    episode_path = output / "episode_metrics.csv"
    blocks = pd.read_csv(episode_path)
    paired = blocks.pivot(index=["algorithm", "seed", "condition", "block"], columns="arm", values="matched_digest")
    if set(paired) != set(ARMS) or paired.isna().any().any() or not paired.nunique(axis=1).eq(1).all() or (
        blocks.hours.sum() != manifest["controller_hour_budget"]
    ):
        raise ValueError("Saved rollouts are incomplete or unmatched")
    regressions = pd.read_csv(output / "prior_regressions_hourly.csv")
    regressions["timestamp_local"] = pd.to_datetime(regressions.timestamp_utc, utc=True).dt.tz_convert(TZ)
    figures(output, pd.read_csv(output / "arm_metrics.csv"), regressions)
    write_json(output / "completed.json", {
        "controller_hours": int(blocks.hours.sum()),
        "rollout_wall_seconds_from_file_timestamps": episode_path.stat().st_mtime - source.stat().st_mtime,
        "figure_recovery_seconds": perf_counter() - started,
        "max_physical_residual_kwh": float(blocks.max_physical_residual.max()),
        "training_transitions": 0, "reserved_rollout_hours": 0, "previous_controls_reproduced": True,
        "figures_recovered_without_replay": True,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--finish-saved", type=Path, required=True)
    finish_saved(parser.parse_args().finish_saved)
