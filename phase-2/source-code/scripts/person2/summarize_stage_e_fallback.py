"""Analyze matched development episodes for the causal fallback experiment."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aem.dataset import TZ
from summarize_stage_c import bootstrap_indices, confidence

ADDITIVE = [
    "hours", "outage_hours", "outage_load_kwh", "outage_served_kwh", "unmet_load_kwh", "net_energy_cost_eur",
    "import_emissions_kg", "battery_fade_kwh", "battery_charge_kwh", "battery_discharge_kwh",
    "battery_throughput_kwh", "sum_outage_soc", "sum_decision_seconds", "intervention", "no_effect_intervention",
    "low_soc_opportunity", "missed_opportunity", "dispatch_adjusted",
]
PAIR_METRICS = [
    "coverage", "unmet_load_kwh", "net_energy_cost_eur", "import_emissions_kg", "battery_fade_kwh",
    "battery_throughput_kwh", "mean_outage_soc", "decision_ms",
]


def metrics(frame):
    result = frame.copy()
    for name, numerator, denominator in (
        ("coverage", "outage_served_kwh", "outage_load_kwh"),
        ("mean_outage_soc", "sum_outage_soc", "outage_hours"),
        ("decision_ms", "sum_decision_seconds", "hours"),
        ("activation_fraction", "intervention", "hours"),
        ("no_effect_fraction", "no_effect_intervention", "intervention"),
        ("miss_fraction", "missed_opportunity", "low_soc_opportunity"),
    ):
        result[name] = result[numerator] / result[denominator].where(result[denominator] > 0)
    result["decision_ms"] *= 1000
    return result


def paired_tables(blocks, output, plan):
    absolute, paired = [], []
    rng = np.random.default_rng(plan["bootstrap_seed"])
    # The three primary development conditions share one profile; the late winter analogue is also shown separately.
    scopes = [("all", blocks), ("stage_c_panel", blocks.loc[blocks.condition.ne("winter_late_development")])]
    scopes.extend(blocks.groupby("condition", sort=False))
    for scope, subset in scopes:
        keys = ["algorithm", "seed"]
        for (algorithm, seed), seed_rows in subset.groupby(keys):
            by_arm = {arm: rows.groupby("block")[ADDITIVE].sum().sort_index()
                      for arm, rows in seed_rows.groupby("arm")}
            original, guarded = (by_arm[arm] for arm in ("original", "fallback"))
            if not original.index.equals(guarded.index):
                raise ValueError("Bootstrap requires matched calendar blocks")
            draws = bootstrap_indices(original.index, plan["bootstrap_replicates"], rng)
            pooled, boot = {}, {}
            for arm, table in by_arm.items():
                pooled[arm] = metrics(table.sum().to_frame().T).iloc[0]
                boot[arm] = metrics(pd.DataFrame(table.to_numpy()[draws].sum(axis=1), columns=ADDITIVE))
                absolute.append({"scope": scope, "algorithm": algorithm, "seed": seed, "arm": arm,
                                 "blocks": len(table), **pooled[arm].to_dict()})
            differences = metrics(guarded) - metrics(original)
            for key in PAIR_METRICS:
                low, high = confidence(boot["fallback"][key] - boot["original"][key])
                paired.append({"scope": scope, "algorithm": algorithm, "seed": seed, "metric": key,
                               "paired_blocks": int(differences[key].count()),
                               "delta": pooled["fallback"][key] - pooled["original"][key],
                               "block_mean_delta": differences[key].mean(), "block_delta_sd": differences[key].std(),
                               "ci95_low": low, "ci95_high": high})
    absolute = pd.DataFrame(absolute)
    absolute.to_csv(output / "seed_arm_metrics.csv", index=False)
    pd.DataFrame(paired).to_csv(output / "paired_seed_differences.csv", index=False)
    return absolute


def interventions(output, blocks):
    columns = ["algorithm", "seed", "condition", "block", "arm", "reason", "intervention", "no_effect_intervention",
               "battery_power_applied_kw", "same_state_unguarded_applied_kw", "decision_seconds"]
    raw = pd.concat([pd.read_csv(path, usecols=columns) for path in (output / "hourly").glob("*.csv.gz")],
                    ignore_index=True)
    guarded = raw.loc[raw.arm.eq("fallback") & raw.intervention].copy()
    guarded["power_delta_kw"] = guarded.battery_power_applied_kw - guarded.same_state_unguarded_applied_kw
    group = ["algorithm", "seed", "condition", "reason"]
    guarded.groupby(group).agg(hours=("intervention", "size"), no_effect=("no_effect_intervention", "sum"),
                                power_shift_kw_sum=("power_delta_kw", "sum")).to_csv(output / "interventions.csv")
    raw.groupby(["algorithm", "seed", "arm"]).decision_seconds.agg(
        mean_ms=lambda values: values.mean() * 1000, p95_ms=lambda values: values.quantile(0.95) * 1000,
        max_ms=lambda values: values.max() * 1000).to_csv(output / "latency.csv")
    connected = blocks.loc[blocks.condition.eq("connected")].groupby(["algorithm", "seed", "arm"])[ADDITIVE].sum()
    metrics(connected).to_csv(output / "connected_only_overhead.csv")


def paired_episodes(blocks, output):
    keys = ["algorithm", "seed", "condition", "block"]
    fields = ["coverage", "unmet_load_kwh", "net_energy_cost_eur", "battery_fade_kwh", "battery_throughput_kwh"]
    values = metrics(blocks).set_index([*keys, "arm"])
    original, fallback = (values.xs(arm, level="arm")[fields].sort_index()
                          for arm in ("original", "fallback"))
    if not original.index.equals(fallback.index):
        raise AssertionError("Episode-level data are not matched")
    original.add_prefix("original_").join(fallback.add_prefix("fallback_")).join(
        (fallback - original).add_prefix("delta_")).to_csv(output / "paired_episode_differences.csv")


def plots(output, absolute, blocks):
    folder = output / "figures"
    folder.mkdir()
    rows = absolute.loc[absolute.scope.eq("all")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    labels = ["Original", "Fallback"]
    for (algorithm, seed), pair in rows.groupby(["algorithm", "seed"]):
        order = pair.set_index("arm").loc[["original", "fallback"]]
        for ax, key, title in ((axes[0], "coverage", "Outage coverage (%)"),
                               (axes[1], "battery_fade_kwh", "Battery fade (kWh)")):
            scale = 100 if key == "coverage" else 1
            ax.plot(labels, scale * order[key], marker="o", label=f"{algorithm.upper()} {seed}")
            ax.set_ylabel(title)
            ax.grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.savefig(folder / "seed_reliability_and_wear.png", dpi=160)
    plt.close(fig)

    baseline = blocks.loc[blocks.algorithm.eq("double_dqn") & blocks.seed.eq(29)
                          & blocks.condition.eq("winter_late_development") & blocks.arm.eq("original")]
    worst = baseline.loc[baseline.outage_unmet_kwh.idxmax(), "block"]
    cols = ["block", "condition", "arm", "timestamp_utc", "soc_before", "grid_available"]
    trace = pd.read_csv(output / "hourly/double_dqn_seed29.csv.gz", usecols=cols)
    trace = trace.loc[trace.block.eq(worst) & trace.condition.eq("winter_late_development")].copy()
    trace["local"] = pd.to_datetime(trace.timestamp_utc, utc=True).dt.tz_convert(TZ)
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    for arm, data in trace.groupby("arm", sort=False):
        ax.step(data.local, data.soc_before * 100, where="post", label=arm.capitalize())
        if arm == "original":
            for time in data.loc[data.grid_available.eq(0), "local"]:
                ax.axvspan(time, time + pd.Timedelta(hours=1), color="#adb4bd", alpha=0.15)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b", tz=TZ))
    ax.set_ylabel("Opening hourly SOC (%)")
    ax.set_title(f"Seed 29: most unmet energy on an original late-development block ({worst})")
    ax.legend()
    fig.savefig(folder / "seed29_development_soc.png", dpi=160)
    plt.close(fig)


def summarize(blocks, output, plan):
    absolute = paired_tables(blocks, output, plan)
    interventions(output, blocks)
    paired_episodes(blocks, output)
    plots(output, absolute, blocks)
