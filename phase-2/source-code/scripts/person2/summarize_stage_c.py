"""Summarize paired Stage C episodes and retain conditional inference explicitly."""
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from benchmark_stage_c import ADJUSTMENT_CAUSES, EPS

ADDITIVE = [
    "hours", "net_energy_cost_eur", "import_emissions_kg", "unmet_load_kwh", "outage_unmet_kwh",
    "outage_load_kwh", "outage_served_kwh", "battery_fade_kwh", "outage_fade_kwh", "connected_fade_kwh",
    "outage_discharge_kwh", "connected_discharge_kwh", "pv_generation_kwh", "pv_used_kwh", "pv_load_supply_kwh",
    "load_kwh", "sum_decision_seconds", "adjusted_hours", "degradation_cost_eur", "pv_curtailed_kwh",
]
PRIMARY = ["idle", "rule", "mpc", "mappo", "double_dqn"]
BOOT_METRICS = [
    "net_energy_cost_eur", "import_emissions_kg", "unmet_load_kwh", "outage_served_fraction",
    "battery_fade_kwh", "pv_utilization_ratio", "energy_autarky", "mean_decision_ms", "adjustment_fraction",
]


def metrics(frame):
    result = frame.copy()
    for name, numerator, denominator in (
        ("outage_served_fraction", "outage_served_kwh", "outage_load_kwh"),
        ("pv_utilization_ratio", "pv_used_kwh", "pv_generation_kwh"),
        ("energy_autarky", "pv_load_supply_kwh", "load_kwh"),
        ("adjustment_fraction", "adjusted_hours", "hours"),
    ):
        result[name] = result[numerator] / result[denominator].where(result[denominator] > 0)
    result["mean_decision_ms"] = 1000 * result.sum_decision_seconds / result.hours
    result["bill_plus_capacity_wear_eur"] = result.net_energy_cost_eur + result.degradation_cost_eur
    return result


def bootstrap_indices(blocks, replicates, rng):
    """Sample whole calendar blocks by start season, in common across the roster."""
    month = pd.to_datetime(blocks).month.to_numpy()
    seasons = month % 12 // 3
    return np.concatenate([rng.choice(np.flatnonzero(seasons == season),
                                      (replicates, int((seasons == season).sum())), replace=True)
                           for season in np.unique(seasons)], axis=1)


def confidence(values):
    valid = values.dropna().to_numpy()
    return np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else [np.nan, np.nan]


def trials(blocks, output, config):
    recorded = blocks.copy()
    recorded["comparison_group"] = recorded.family.where(recorded.family.ne("mpc_wear"), recorded.controller)
    crossed = recorded.groupby(["comparison_group", "condition", "block"])[ADDITIVE].mean().reset_index()
    absolute, paired, paired_blocks = [], [], []
    rng = np.random.default_rng(config["bootstrap_seed"])
    case_panels = [("all", crossed)] + list(crossed.groupby("condition"))
    for panel, frame in case_panels:
        series = {name: group.groupby("block")[ADDITIVE].sum().sort_index() for name, group in
                  frame.groupby("comparison_group")}
        elements = next(iter(series.values())).index
        if any(not value.index.equals(elements) for value in series.values()):
            raise AssertionError("Cannot bootstrap unmatched calendar blocks")
        draw = bootstrap_indices(elements, config["bootstrap_replicates"], rng)
        estimates, totals, individually = {}, {}, {}
        for name, rows in series.items():
            pooled = metrics(rows.sum().to_frame().T).iloc[0]
            totals[name] = pooled
            estimates[name] = metrics(pd.DataFrame(rows.to_numpy()[draw].sum(axis=1), columns=ADDITIVE))
            individually[name] = metrics(rows)
            record = {"panel": panel, "controller": name, "calendar_blocks": len(rows), **pooled.to_dict()}
            for key in BOOT_METRICS:
                record[f"{key}_block_mean"] = individually[name][key].mean()
                record[f"{key}_block_sd"] = individually[name][key].std(ddof=1)
                record[f"{key}_ci95_low"], record[f"{key}_ci95_high"] = confidence(estimates[name][key])
            absolute.append(record)
        names = [*PRIMARY, *sorted(set(series) - set(PRIMARY))]
        for reference, challenger in combinations(names, 2):
            difference = individually[challenger][BOOT_METRICS] - individually[reference][BOOT_METRICS]
            paired_blocks.append(difference.assign(panel=panel, reference=reference, challenger=challenger))
            for key in BOOT_METRICS:
                low, high = confidence(estimates[challenger][key] - estimates[reference][key])
                sd, mean = difference[key].std(ddof=1), difference[key].mean()
                paired.append({"panel": panel, "reference": reference, "challenger": challenger, "metric": key,
                               "paired_blocks": int(difference[key].count()),
                               "pooled_delta": totals[challenger][key] - totals[reference][key],
                               "block_mean_delta": mean, "block_delta_sd": sd,
                               "paired_dz": mean / sd if sd > EPS else np.nan,
                               "ci95_low": low, "ci95_high": high})
    pd.DataFrame(absolute).to_csv(output / "controller_statistics.csv", index=False)
    pd.DataFrame(paired).to_csv(output / "paired_statistics.csv", index=False)
    pd.concat(paired_blocks).reset_index().to_csv(output / "paired_block_differences.csv", index=False)
    by_seed = metrics(recorded.loc[recorded.seed.notna()].groupby(["family", "seed"])[ADDITIVE].sum())
    by_seed.to_csv(output / "retained_seed_metrics.csv")
    by_seed[BOOT_METRICS].groupby("family").agg(["mean", "std"]).to_csv(output / "retained_seed_variability.csv")
    return pd.DataFrame(absolute)


def hourly_diagnostics(output):
    columns = [*ADJUSTMENT_CAUSES, "controller", "family", "condition", "dispatch_adjusted",
               "simulator_battery_clip", "outage_auto_backup", "grid_available", "forecast_applied_kw",
               "battery_power_requested_kw", "battery_power_applied_kw", "decision_seconds", "solve_seconds",
               "solver_status", "pv_curtailed_forced_kwh", "battery_charge_kwh", "battery_discharge_kwh",
               "battery_fade_kwh"]
    data = pd.concat([pd.read_csv(path, usecols=columns) for path in sorted((output / "hourly").glob("*.csv.gz"))],
                     ignore_index=True)
    data["group"] = data.family.where(data.family.ne("mpc_wear"), data.controller)
    causes, timings, planning = [], [], []
    for (name, condition), rows in pd.concat([data, data.assign(condition="all")]).groupby(["group", "condition"]):
        adjusted = rows.dispatch_adjusted
        out = rows.grid_available.eq(0)
        record = {"controller": name, "condition": condition, "hours": len(rows),
                  "adjusted_hours": int(adjusted.sum()), "adjustment_fraction": adjusted.mean(),
                  "simulator_battery_clip_hours": int((adjusted & rows.simulator_battery_clip).sum()),
                  "adjusted_outage_hours": int((adjusted & out).sum()),
                  "adjusted_connected_hours": int((adjusted & ~out).sum()),
                  "outage_auto_backup_hours": int(rows.outage_auto_backup.sum()),
                  "forced_curtailment_hours": int(rows.pv_curtailed_forced_kwh.gt(EPS).sum())}
        for cause in ADJUSTMENT_CAUSES:
            record[f"{cause}_hours"] = int(rows[cause].gt(EPS).sum())
            record[f"{cause}_sum"] = rows[cause].sum()
        causes.append(record)
        for key in ("decision_seconds", "solve_seconds"):
            values = 1000 * rows[key].dropna()
            if not values.empty:
                timings.append({"controller": name, "condition": condition, "measurement": key,
                                "calls": len(values), "mean_ms": values.mean(), "sd_ms": values.std(),
                                "median_ms": values.median(), "p95_ms": values.quantile(0.95),
                                "max_ms": values.max(),
                                "fallbacks": int(rows.solver_status.dropna().ne("solved").sum())})
        forecast = rows.loc[rows.forecast_applied_kw.notna()]
        if not forecast.empty:
            predicted = (forecast.forecast_applied_kw - forecast.battery_power_requested_kw).abs().gt(EPS)
            realized = forecast.dispatch_adjusted
            mismatch = (forecast.forecast_applied_kw - forecast.battery_power_applied_kw).abs()
            planning.append({"controller": name, "condition": condition, "hours": len(forecast),
                             "predicted_adjustments": int(predicted.sum()),
                             "predicted_and_realized_adjustments": int((predicted & realized).sum()),
                             "unanticipated_realized_adjustments": int((~predicted & realized).sum()),
                             "predicted_only_adjustments": int((predicted & ~realized).sum()),
                             "projected_vs_applied_mae_kw": mismatch.mean()})
    pd.DataFrame(causes).to_csv(output / "adjustment_reasons.csv", index=False)
    pd.DataFrame(timings).to_csv(output / "runtime_summary.csv", index=False)
    pd.DataFrame(planning).to_csv(output / "forecast_adjustments.csv", index=False)
    return pd.DataFrame(causes)


def figures(absolute, causes, output):
    folder = output / "figures"
    folder.mkdir()
    labels = {"idle": "Idle", "rule": "SOC-reserve rule", "mpc": "Causal MPC",
              "mpc_wear2": "MPC, 2× wear price", "mpc_wear5": "MPC, 5× wear price",
              "mappo": "MAPPO", "double_dqn": "Double DQN"}
    overall = absolute.loc[absolute.panel.eq("all")]
    cols = [("net_energy_cost_eur", "Net operating bill (€)"), ("import_emissions_kg", "Import CO₂ (kg)"),
            ("outage_unmet_kwh", "Unmet outage demand (kWh)"), ("battery_fade_kwh", "Battery fade (kWh)")]
    primary = overall.set_index("controller").loc[PRIMARY]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained")
    for ax, (key, title) in zip(axes.flat, cols):
        ax.barh([labels[name] for name in primary.index], primary[key], color="#2d6884")
        ax.set_title(title)
        ax.grid(alpha=0.22, axis="x")
    fig.savefig(folder / "controller_kpis.png", dpi=160)
    plt.close(fig)

    rows = causes.loc[causes.condition.eq("all")].set_index("controller").loc[PRIMARY]
    columns = [f"{cause}_sum" for cause in ADJUSTMENT_CAUSES if rows[f"{cause}_sum"].sum() > EPS]
    names = {"pv_only_charging_kw_sum": "PV-only charging", "battery_export_prohibited_kw_sum": "No battery export",
             "island_source_sink_kw_sum": "Outage source/sink limits", "equipment_limit_kw_sum": "Equipment power",
             "soc_limit_kw_sum": "SOC", "retirement_limit_kw_sum": "Battery retirement",
             "grid_import_limit_kw_sum": "Grid import", "grid_export_limit_kw_sum": "Grid export",
             "export_permission_kw_sum": "Export permission", "other_intervention_kw_sum": "Other"}
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    bottom = np.zeros(len(rows))
    for col in columns:
        values = (rows[col] / rows.hours * 100).to_numpy()
        ax.barh([labels[name] for name in rows.index], values, left=bottom, label=names[col])
        bottom += values
    ax.set_xlabel("Summed power trimmed per 100 hourly decisions (kW)")
    ax.legend()
    fig.savefig(folder / "setpoint_adjustments.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for item in overall.itertuples():
        primary_mpc = item.controller == "mpc"
        ax.scatter(item.battery_fade_kwh, item.outage_unmet_kwh, label=labels[item.controller],
                   marker="D" if primary_mpc else "o")
    ax.set_xlabel("Battery capacity fade (kWh)")
    ax.set_ylabel("Unmet outage demand (kWh)")
    ax.grid(alpha=0.22)
    ax.legend()
    fig.savefig(folder / "reliability_and_battery_fade.png", dpi=160)
    plt.close(fig)


def summarize(blocks, output, config):
    absolute = trials(blocks, output, config)
    causes = hourly_diagnostics(output)
    figures(absolute, causes, output)
