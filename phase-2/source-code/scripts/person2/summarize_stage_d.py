"""Aggregate the complete paired reserved panel and quantify calendar-block uncertainty."""
import argparse
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from summarize_stage_c import ADDITIVE, BOOT_METRICS, PRIMARY, bootstrap_indices, confidence, metrics

FLOWS = ADDITIVE + [
    "battery_charge_kwh", "battery_discharge_kwh", "battery_throughput_kwh",
    "battery_violations", "grid_violations", "infeasible_commands", "solver_fallback_hours",
]
ENDPOINTS = BOOT_METRICS + ["outage_unmet_kwh", "battery_charge_kwh", "battery_discharge_kwh",
                            "battery_throughput_kwh"]
LABELS = {"idle": "Idle", "rule": "SOC-reserve rule", "mpc": "Causal MPC",
          "mappo": "MAPPO", "double_dqn": "Double DQN"}


def season_for(blocks):
    month = pd.DatetimeIndex(pd.to_datetime(blocks)).month.to_numpy()
    return np.asarray(["DJF", "MAM", "JJA", "SON"])[month % 12 // 3]


def analyze(blocks, output, design, config):
    cells = blocks.groupby(["family", "condition", "block"])[FLOWS].mean().reset_index()
    cells["season"] = season_for(cells.block)
    pools = [("panel", "all", cells)]
    pools += [("condition", name, group) for name, group in cells.groupby("condition", sort=False)]
    pools += [("season", name, group) for name, group in cells.groupby("season")]
    totals, pairs, intervals = [], [], []
    rng = np.random.default_rng(design["paired_bootstrap_rng_seed"])
    for kind, name, frame in pools:
        groups = {controller: group.groupby("block")[FLOWS].sum().sort_index()
                  for controller, group in frame.groupby("family")}
        indices = groups[PRIMARY[0]].index
        if any(not rows.index.equals(indices) for rows in groups.values()):
            raise AssertionError("Calendar bootstrap requires complete paired blocks")
        draw = bootstrap_indices(indices, design["paired_bootstrap_replicates"], rng)
        pooled, boot, block_values = {}, {}, {}
        for controller, rows in groups.items():
            pooled[controller] = metrics(rows.sum().to_frame().T).iloc[0]
            block_values[controller] = metrics(rows)
            boot[controller] = metrics(pd.DataFrame(rows.to_numpy()[draw].sum(axis=1), columns=FLOWS))
            totals.append({"scope": kind, "stratum": name, "controller": controller, "blocks": len(indices),
                           **pooled[controller].to_dict()})
            for endpoint in ENDPOINTS:
                values = block_values[controller][endpoint]
                low, high = confidence(boot[controller][endpoint])
                intervals.append({"scope": kind, "stratum": name, "controller": controller, "metric": endpoint,
                                  "blocks": int(values.count()), "panel_value": pooled[controller][endpoint],
                                  "block_mean": values.mean(), "block_sd": values.std(ddof=1),
                                  "ci95_low": low, "ci95_high": high})
        for reference, challenger in combinations(PRIMARY, 2):
            for endpoint in ENDPOINTS:
                delta = boot[challenger][endpoint] - boot[reference][endpoint]
                low, high = confidence(delta)
                matched = block_values[challenger][endpoint] - block_values[reference][endpoint]
                primary = (kind == "panel" and endpoint == "unmet_load_kwh"
                           and reference in PRIMARY[:3] and challenger in PRIMARY[3:])
                simultaneous_low = simultaneous_high = np.nan
                conclusion = "descriptive"
                if primary:
                    tail = (1 - config["simultaneous_primary_family_confidence"]) / (2 * 6)
                    simultaneous_low, simultaneous_high = delta.quantile([tail, 1 - tail])
                    conclusion = ("lower" if simultaneous_high < 0 else "higher" if simultaneous_low > 0
                                  else "inconclusive")
                pairs.append({"scope": kind, "stratum": name, "reference": reference, "challenger": challenger,
                              "metric": endpoint, "paired_blocks": int(matched.count()),
                              "pooled_delta": pooled[challenger][endpoint] - pooled[reference][endpoint],
                              "block_mean_delta": matched.mean(), "block_delta_sd": matched.std(ddof=1),
                              "ci95_low": low, "ci95_high": high, "primary_family": primary,
                              "simultaneous_ci95_low": simultaneous_low, "simultaneous_ci95_high": simultaneous_high,
                              "inference": conclusion})
    summary = pd.DataFrame(totals)
    summary.to_csv(output / "controller_metrics.csv", index=False)
    pd.DataFrame(intervals).to_csv(output / "confidence_intervals.csv", index=False)
    pd.DataFrame(pairs).to_csv(output / "paired_comparisons.csv", index=False)
    metrics(cells).to_csv(output / "paired_calendar_blocks.csv", index=False)
    return summary


def seed_and_worst_cases(blocks, summary, output):
    table = blocks.loc[blocks.seed.notna()]
    seed_case = metrics(table.groupby(["family", "seed", "condition"])[FLOWS].sum())
    seed_case.to_csv(output / "seed_condition_metrics.csv")
    seed_totals = metrics(table.groupby(["family", "seed"])[FLOWS].sum())
    seed_totals.to_csv(output / "seed_metrics.csv")
    seed_totals[ENDPOINTS].groupby("family").agg(["mean", "std"]).to_csv(output / "seed_mean_sd.csv")
    worst = []
    by_cell = metrics(blocks).loc[lambda data: data.outage_load_kwh.gt(0)].copy()
    by_family = summary.loc[summary.scope.eq("condition") & summary.outage_load_kwh.gt(0)]
    for level, rows, column in (("family_case", by_family, "controller"),
                                 ("snapshot_case", seed_case.reset_index().loc[lambda d: d.outage_load_kwh.gt(0)]
                                  .assign(snapshot=lambda d: d.family + "_seed" + d.seed.astype(int).astype(str)), "snapshot"),
                                 ("policy_block", by_cell, "controller")):
        for entity, group in rows.groupby(column):
            for criterion, ix in (
                ("most_unmet_kwh", group.outage_unmet_kwh.idxmax()),
                ("lowest_coverage", group.outage_served_fraction.idxmin()),
            ):
                row = group.loc[ix]
                worst.append({"level": level, "entity": entity, "criterion": criterion,
                              "case": row.get("stratum", row.get("condition")), "block": row.get("block"),
                              "outage_load_kwh": row.outage_load_kwh, "unmet_kwh": row.outage_unmet_kwh,
                              "coverage": row.outage_served_fraction, "fade_kwh": row.battery_fade_kwh})
    pd.DataFrame(worst).to_csv(output / "worst_case_analysis.csv", index=False)


def latency(output):
    keys = ["family", "controller", "condition", "decision_seconds", "solve_seconds", "solver_status"]
    raw = pd.concat([pd.read_csv(path, usecols=keys) for path in sorted((output / "hourly").glob("*.csv.gz"))],
                    ignore_index=True)
    rows = []
    for name, subset in raw.groupby("family"):
        for key in ("decision_seconds", "solve_seconds"):
            values = 1000 * subset[key].dropna()
            if not values.empty:
                rows.append({"controller": name, "measurement": key, "n": len(values), "mean_ms": values.mean(),
                             "sd_ms": values.std(ddof=1), "p95_ms": values.quantile(0.95), "max_ms": values.max(),
                             "fallback_hours": int(subset.solver_status.dropna().ne("solved").sum())})
    pd.DataFrame(rows).to_csv(output / "latency.csv", index=False)


def figures(summary, output):
    folder = output / "figures"
    folder.mkdir()
    cases = summary.loc[summary.scope.eq("condition") & summary.outage_load_kwh.gt(0)]
    coverage = cases.pivot(index="stratum", columns="controller", values="outage_served_fraction")[PRIMARY]
    fig, ax = plt.subplots(figsize=(9, 7), layout="constrained")
    color = ax.imshow(100 * coverage, vmin=0, vmax=100, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(PRIMARY)), [LABELS[key] for key in PRIMARY], rotation=15, ha="right")
    ax.set_yticks(range(len(coverage)), [name.replace("_", " ") for name in coverage.index])
    fig.colorbar(color, ax=ax, label="Outage coverage (%)")
    fig.savefig(folder / "scenario_outage_coverage.png", dpi=160)
    plt.close(fig)

    season = summary.loc[summary.scope.eq("season")].pivot(
        index="stratum", columns="controller", values="outage_served_fraction").loc[["DJF", "MAM", "JJA", "SON"]]
    fig, ax = plt.subplots(figsize=(8.5, 4.7), layout="constrained")
    for controller in PRIMARY:
        ax.plot(season.index, 100 * season[controller], marker="o", label=LABELS[controller])
    ax.set_ylabel("Outage coverage (%)")
    ax.set_title("Coverage by calendar block start season")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(folder / "seasonal_coverage.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.7), layout="constrained")
    for row in summary.loc[summary.scope.eq("panel")].itertuples():
        ax.scatter(row.net_energy_cost_eur, row.unmet_load_kwh, label=LABELS[row.controller])
    ax.set_xlabel("Net operating bill (€)")
    ax.set_ylabel("Unmet load (kWh)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.savefig(folder / "operating_cost_and_reliability.png", dpi=160)
    plt.close(fig)


def summarize(blocks, output, design, config):
    summary = analyze(blocks, output, design, config)
    seed_and_worst_cases(blocks, summary, output)
    latency(output)
    figures(summary, output)


def analyze_existing(output):
    """Recover derived tables from a completed rollout roster without rerunning it."""
    from _common import ROOT, write_json
    from benchmark_stage_d import PLAN, digest
    from run_model_excellence_pilot import hashes
    from aem.config import load_yaml

    started = perf_counter()
    frozen_path = output / "frozen_protocol.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    protected_path = output / "protected_sha256_after.json"
    protected = json.loads(protected_path.read_text(encoding="utf-8"))
    if protected != hashes() or protected != frozen["protected_sha256_before"]:
        raise ValueError("Checkpoint hashes disagree with completed rollouts")
    for path, checksum in frozen["file_sha256"].items():
        if ROOT / path != Path(__file__).resolve() and digest(ROOT / path) != checksum:
            raise ValueError(f"Frozen rollout input changed: {path}")
    manifest = json.loads((output / "reserved_scenario_manifest.json").read_text(encoding="utf-8"))
    episode_path = output / "episode_metrics.csv"
    blocks = pd.read_csv(episode_path)
    paired = blocks.pivot(index=["condition", "block"], columns="controller", values="matched_digest")
    expected_pairs = {(row["case"], row["block"]) for row in manifest}
    expected_controllers = {row[0] for row in frozen["roster"]}
    if set(paired.index) != expected_pairs or set(paired.columns) != expected_controllers or (
        paired.isna().any().any() or not paired.nunique(axis=1).eq(1).all()
    ):
        raise ValueError("Incomplete or unmatched saved rollouts")
    cases = {row["case"] for row in manifest}
    if {path.name for path in (output / "hourly").glob("*.csv.gz")} != {f"{name}.csv.gz" for name in cases}:
        raise ValueError("Incomplete saved hourly traces")
    if blocks.hours.sum() > frozen["max_controller_hours"] or (
        blocks[["battery_violations", "grid_violations", "infeasible_commands"]].to_numpy().any()
    ):
        raise ValueError("Saved results violate the frozen budget or physical checks")
    cfg = load_yaml(PLAN)
    summarize(blocks, output, load_yaml(ROOT / cfg["benchmark_design"]), cfg)
    write_json(output / "completed.json", {
        "controller_hours": int(blocks.hours.sum()), "hours_per_policy": int(blocks.hours.sum() / len(expected_controllers)),
        "case_count": len(cases), "calendar_blocks": int(blocks.block.nunique()), "training_transitions": 0,
        "rollout_wall_seconds_from_file_timestamps": episode_path.stat().st_mtime - frozen_path.stat().st_mtime,
        "recovery_analysis_wall_seconds": perf_counter() - started,
        "max_physical_residual_kwh": float(blocks.max_physical_residual_kwh.max()),
        "battery_violations": int(blocks.battery_violations.sum()), "grid_violations": int(blocks.grid_violations.sum()),
        "infeasible_commands": int(blocks.infeasible_commands.sum()), "analysis_recovered_without_replay": True,
        "analysis_sha256": digest(Path(__file__).resolve()),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--existing-output", type=Path, required=True)
    analyze_existing(parser.parse_args().existing_output)
