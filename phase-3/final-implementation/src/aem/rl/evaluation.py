"""Roll out decentralized policies and aggregate simulator accounting."""
from collections import Counter
from dataclasses import replace
import pandas as pd
import numpy as np

from aem.models.provenance import ORIGINS
from aem.scenarios import list_scenarios, load_scenario
from .actions import AGENTS, ACTION_COUNTS, action_label

FLOW_TOTALS = (
    "net_energy_cost_eur", "grid_import_kwh", "grid_export_kwh", "import_emissions_kg",
    "load_kwh", "load_served_kwh", "unmet_load_kwh", "pv_generation_kwh", "pv_used_kwh",
    "pv_curtailed_kwh", "pv_to_load_kwh", "pv_to_battery_kwh", "grid_to_load_kwh",
    "battery_charge_kwh", "battery_discharge_kwh", "battery_fade_kwh", "degradation_cost_eur",
    "grid_to_battery_kwh", "pv_curtailed_voluntary_kwh", "pv_curtailed_forced_kwh",
    "battery_self_discharge_kwh", "battery_conversion_loss_kwh",
    *(f"battery_{source}_{flow}_kwh" for source in ORIGINS
      for flow in ("discharge", "to_load", "to_grid", "loss")),
)


def heldout_scenarios(all_heldout=False):
    """Return the previous benchmark suite or all compatible seasonal test scenarios."""
    names = ("base_test", "outage_stress_test", "load_high_test", "pv_low_test", "battery_aged_test")
    base, outage, high_load, low_pv, aged = map(load_scenario, names)
    scenarios = (base, outage, high_load, low_pv, aged,
                 replace(outage, name="outage_low_soc_test", initial_soc=0.20),
                 replace(outage, name="outage_high_soc_test", initial_soc=0.80))
    if not all_heldout:
        return scenarios
    present = {scenario.name for scenario in scenarios}
    eligible = set(base.days())
    additional = []
    for name in list_scenarios():
        scenario = load_scenario(name)
        if name not in present and scenario.split == "test" and scenario.split_column == base.split_column:
            if not set(scenario.days()).issubset(eligible):
                raise ValueError(f"{name} crosses the benchmark's held-out split")
            additional.append(scenario)
    return (*scenarios, *additional)


def rollout(env, start, policy=None, on_decision=None):
    observation, _ = env.reset(options={"start": start})
    rows = []
    done = False
    while not done:
        if policy is None:
            observation, reward, done, _, info = env.step_idle_reference()
        else:
            action = policy.act({key: observation[key] for key in AGENTS})
            if on_decision is not None:
                on_decision(observation, action)
            observation, reward, done, _, info = env.step(action)
        rows.append({
            **info["flows"], **info["control"], "reward": reward, "timestamp_utc": info["timestamp_utc"],
            "battery_action": None if policy is None else action["battery"],
            "grid_action": None if policy is None else action["grid"],
            "notes": "|".join(info["notes"]),
            **{f"reward_{key}": value for key, value in info["reward_terms"].items()},
        })
    return pd.DataFrame(rows)


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else None


def summarize(frame, battery, *, include_billing=False):
    if frame.empty:
        raise ValueError("Evaluation needs at least one simulated hour")
    numeric = frame.loc[:, [*FLOW_TOTALS, "reward", "balance_residual_kwh", "grid_available"]]
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Required evaluation flows must be finite")
    totals = {key: float(frame[key].sum()) for key in FLOW_TOTALS}
    if include_billing:
        billing = frame[["import_cost_eur", "export_revenue_eur"]]
        if not np.isfinite(billing.to_numpy()).all():
            raise ValueError("Billing components must be finite")
        bill_residual = billing["import_cost_eur"] - billing["export_revenue_eur"] - frame["net_energy_cost_eur"]
        if bill_residual.abs().max() > 1e-9:
            raise AssertionError("Import debits and export revenues do not reconcile with the net bill")
        totals.update({key: float(billing[key].sum()) for key in billing})
    outage = frame["grid_available"] == 0
    replacement_value = battery.replacement_cost_eur_per_kwh * battery.usable_capacity_kwh
    wear_replacement = (totals["battery_discharge_kwh"] * replacement_value
                        / battery.warranty_throughput_kwh)
    wear_capacity = totals["battery_fade_kwh"] * battery.replacement_cost_eur_per_kwh
    pv_supply = totals["pv_to_load_kwh"] + totals["battery_pv_to_load_kwh"]
    grid_supply = totals["grid_to_load_kwh"] + totals["battery_grid_to_load_kwh"]
    unknown_supply = totals["battery_unknown_to_load_kwh"]
    source_residual = (frame["pv_to_load_kwh"] + frame["grid_to_load_kwh"] + frame["unmet_load_kwh"]
                       + sum(frame[f"battery_{source}_to_load_kwh"] for source in ORIGINS)
                       - frame["load_kwh"]).abs().max()
    if source_residual > 1e-9:
        raise AssertionError("Hourly demand and energy origins do not reconcile")
    utilization = _ratio(totals["pv_used_kwh"], totals["pv_generation_kwh"])
    return {
        **totals,
        "hours": len(frame),
        "outage_hours": int(outage.sum()),
        "outage_unmet_kwh": float(frame.loc[outage, "unmet_load_kwh"].sum()),
        "outage_served_kwh": float(frame.loc[outage, "load_served_kwh"].sum()),
        "outage_battery_discharge_kwh": float(frame.loc[outage, "battery_discharge_kwh"].sum()),
        "outage_served_fraction": _ratio(frame.loc[outage, "load_served_kwh"].sum(),
                                         frame.loc[outage, "load_kwh"].sum()),
        "max_balance_residual_kwh": float(frame["balance_residual_kwh"].abs().max()),
        "max_source_residual_kwh": float(source_residual),
        "cumulative_reward": float(frame["reward"].sum()),
        "reward_per_hour": float(frame["reward"].mean()),
        "served_energy_fraction": _ratio(totals["load_served_kwh"], totals["load_kwh"]),
        "pv_self_consumption_ratio": _ratio(totals["pv_to_load_kwh"] + totals["pv_to_battery_kwh"],
                                            totals["pv_generation_kwh"]),
        "local_pv_load_supply_kwh": pv_supply,
        "grid_origin_load_supply_kwh": grid_supply,
        "unknown_origin_load_supply_kwh": unknown_supply,
        "energy_autarky": _ratio(pv_supply, totals["load_kwh"]),
        "grid_dependency_ratio": _ratio(grid_supply, totals["load_kwh"]),
        "unknown_origin_demand_fraction": _ratio(unknown_supply, totals["load_kwh"]),
        "direct_grid_complement_ratio": _ratio(totals["load_served_kwh"] - totals["grid_to_load_kwh"],
                                               totals["load_kwh"]),
        "renewable_energy_contribution": _ratio(pv_supply, totals["load_served_kwh"]),
        "pv_utilization_ratio": utilization,
        "renewable_utilization": utilization,  # Historical name for this unchanged calculation.
        "battery_round_trip_efficiency": battery.round_trip_efficiency,
        "degradation_capacity_loss_value_eur": wear_capacity,
        "degradation_replacement_over_lifetime_throughput_eur": wear_replacement,
        "cost_with_capacity_loss_value_eur": totals["net_energy_cost_eur"] + wear_capacity,
        "cost_with_replacement_over_lifetime_throughput_eur": totals["net_energy_cost_eur"] + wear_replacement,
        **{f"total_{key}": float(frame[key].sum()) for key in frame if key.startswith("reward_")},
    }


def action_rows(counts):
    """Normalize proposed actions and realized dispatch within each availability state."""
    names = (*AGENTS, "battery_applied")
    rows = []
    for status in ("connected", "outage"):
        for channel in names:
            choices = ACTION_COUNTS[channel] if channel in AGENTS else 3
            total = sum(counts[status, channel, action] for action in range(choices))
            if not total:
                continue
            for action in range(choices):
                count = counts[status, channel, action]
                label = (action_label(channel, action) if channel in AGENTS
                         else ("discharge", "idle", "charge")[action])
                rows.append({"grid_status": status, "channel": channel, "action": action, "label": label,
                             "steps": count, "fraction": count / total})
    return rows


def action_profile(frame):
    counts = Counter()
    for prefix, status in ((1, "connected"), (0, "outage")):
        subset = frame.loc[frame["grid_available"] == prefix]
        applied = subset["battery_power_applied_kw"]
        dispatch = np.select([applied < -1e-9, applied > 1e-9], [0, 2], default=1)
        for channel, values in (("battery", subset["battery_action"].dropna().astype(int)),
                                ("grid", subset["grid_action"].dropna().astype(int)),
                                ("battery_applied", dispatch)):
            for action, count in Counter(values).items():
                counts[status, channel, action] = count
    return action_rows(counts)


def evaluate_policy(env, policy, *, starts=None, on_decision=None, on_dispatch=None, include_billing=False):
    starts = list(env.episodes) if starts is None else starts
    if not starts:
        raise ValueError("Evaluation needs at least one episode")
    frames, blocks = [], []
    for start in starts:
        frame = rollout(env, start, policy, on_decision)
        frames.append(frame)
        blocks.append({"start": start, "days": env.episodes[start],
                       **summarize(frame, env.system_config.battery, include_billing=include_billing)})
    combined = pd.concat(frames, ignore_index=True)
    if on_dispatch is not None:
        on_dispatch(combined)
    return pd.DataFrame(blocks), summarize(combined, env.system_config.battery, include_billing=include_billing)
