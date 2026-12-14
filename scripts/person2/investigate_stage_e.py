"""Read-only forensic replay of the single Stage D late-start block."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from _common import ROOT, write_json
from audit_optimization_round2 import SELECTED, hourly_totals, reconcile
from benchmark_stage_c import matched_digest
from benchmark_stage_d import ReservedScenario, digest
from evaluate_advanced_optimization import verify_physics
from run_model_excellence_pilot import audit_step, hashes
from aem.dataset import TZ, load_day_index, load_hourly
from aem.rl.actions import AGENTS, GRID_CATALOG, action_label, decode_actions
from aem.rl.checkpoints import load_checkpoint
from aem.rl.environment import EnergyEnv
from aem.rl.observations import FEATURES
from aem.rl.rewards import Reward
from aem.rl.training import input_checksums

SOURCE = ROOT / "artifacts/person2/model_excellence/stage_d_generalization_2026-12-14"
CASE, BLOCK = "late_start", "2017-01-16"
SEEDS = (17, 29, 43)
EPS = 1e-9


def replay(scenario, reward, policy):
    env = EnergyEnv(scenario, reward, full_blocks=True, outage_control="agent")
    obs, _ = env.reset(options={"start": BLOCK})
    traces, observations = [], {agent: [] for agent in AGENTS}
    done = False
    while not done:
        public, _ = env.dispatch_observation(0)
        for agent in AGENTS:
            observations[agent].append(obs[agent].copy())
        actions = policy.act({agent: obs[agent] for agent in AGENTS})
        command = decode_actions(actions, public)
        obs, scalar, done, _, info = env.step_dispatch(command)
        flows = info["flows"]
        curtailment, grid_charging, export = GRID_CATALOG[actions["grid"]]
        traces.append({
            **flows, **audit_step(public, flows, env.system_config, command),
            **asdict(command), "timestamp_utc": info["timestamp_utc"], "reward": scalar,
            **{f"reward_{name}": value for name, value in info["reward_terms"].items()},
            "battery_capacity_before_kwh": public["battery_capacity_kwh"],
            "battery_action": actions["battery"], "grid_action": actions["grid"],
            "battery_action_label": action_label("battery", actions["battery"]),
            "grid_action_label": action_label("grid", actions["grid"]),
            "grid_proposed_curtailment": curtailment, "grid_proposed_charging": grid_charging,
            "grid_proposed_export": export, "max_charge_kw": public["max_charge_kw"],
            "max_discharge_kw": public["max_discharge_kw"], "notes": "|".join(info["notes"]),
        })
    frame = pd.DataFrame(traces)
    frame["timestamp_local"] = pd.to_datetime(frame.timestamp_utc, utc=True).dt.tz_convert(TZ)
    frame["available_outage_discharge_kwh"] = np.where(
        frame.grid_available.eq(0),
        np.minimum(frame.max_discharge_kw * env.system_config.step_hours,
                   (frame.load_kwh - frame.pv_available_kwh).clip(lower=0)), 0.0,
    )
    reconcile(frame.filter(regex="^reward_").sum(axis=1), frame.reward, "reward term sum")
    if frame[["battery_violation", "grid_violation", "command_infeasible"]].to_numpy().any():
        raise AssertionError("Physical command or dispatch unexpectedly invalid")
    residual = verify_physics(frame, env.system_config)
    return frame, {key: np.stack(value) for key, value in observations.items()}, residual


def compare_saved(frame, saved, summary):
    saved = saved.sort_values("timestamp_utc").reset_index(drop=True)
    np.testing.assert_array_equal(pd.to_datetime(saved.timestamp_utc, utc=True), frame.timestamp_utc)
    pd.testing.assert_frame_equal(frame[["battery_action", "grid_action"]],
                                  saved[["battery_action", "grid_action"]], check_dtype=False)
    numeric = frame.select_dtypes(include="number").columns.intersection(saved.select_dtypes(include="number").columns)
    reconcile(frame[numeric], saved[numeric], "saved Stage D hourly flows and rewards")
    if matched_digest(frame) != summary.matched_digest:
        raise AssertionError("Opening state or exogenous block fingerprint changed")
    out = frame.loc[frame.grid_available.eq(0)]
    served = out.pv_to_load_kwh.sum() + out.battery_to_load_kwh.sum() + out.grid_to_load_kwh.sum()
    coverage = served / out.load_kwh.sum()
    reconcile([out.load_kwh.sum(), served, out.unmet_load_kwh.sum(), coverage],
              [summary.outage_load_kwh, summary.outage_served_kwh, summary.outage_unmet_kwh,
               summary.outage_served_fraction], "independent coverage calculation")
    return coverage, float((frame[numeric] - saved[numeric]).abs().to_numpy().max())


def summarize_trace(frame):
    out = frame.loc[frame.grid_available.eq(0)]
    connected = frame.loc[frame.grid_available.eq(1)]
    before_first = frame.iloc[:out.index[0]]
    return {
        **hourly_totals(frame), "opening_soc": frame.soc_before.iloc[0],
        "first_outage_soc": out.soc_before.iloc[0], "outage_hours_empty": int(out.soc_before.le(EPS).sum()),
        "outage_charge_kwh": out.battery_charge_kwh.sum(), "outage_discharge_kwh": out.battery_discharge_kwh.sum(),
        "outage_max_feasible_discharge_on_actual_deficit_kwh": out.available_outage_discharge_kwh.sum(),
        "outage_pv_kwh": out.pv_generation_kwh.sum(), "connected_charge_kwh": connected.battery_charge_kwh.sum(),
        "connected_grid_charge_kwh": connected.grid_to_battery_kwh.sum(),
        "connected_discharge_kwh": connected.battery_discharge_kwh.sum(),
        "first_day_connected_charge_kwh": before_first.battery_charge_kwh.sum(),
        "first_day_connected_discharge_kwh": before_first.battery_discharge_kwh.sum(),
        "connected_charge_requests": int(connected.battery_power_requested_kw.gt(EPS).sum()),
        "connected_charge_choices": int(connected.battery_action.ge(3).sum()),
        "connected_grid_charge_permissions": int(connected.allow_grid_charging.sum()),
        **{name: frame[name].sum() for name in frame.filter(regex="^reward_")},
    }


def summarize_days(frame):
    records = []
    for local_date, day in frame.groupby(frame.timestamp_local.dt.date):
        out = day.loc[day.grid_available.eq(0)]
        before = day.loc[day.timestamp_utc.lt(out.timestamp_utc.iloc[0])]
        records.append({
            "local_date": local_date, "opening_soc": day.soc_before.iloc[0], "outage_entry_soc": out.soc_before.iloc[0],
            "outage_exit_soc": out.soc_after.iloc[-1], "peak_before_outage_soc": max(
                before.soc_before.max(), before.soc_after.max()),
            "charge_before_outage_kwh": before.battery_charge_kwh.sum(),
            "discharge_before_outage_kwh": before.battery_discharge_kwh.sum(),
            "grid_charge_before_outage_kwh": before.grid_to_battery_kwh.sum(),
            "charge_choices_before_outage": int(before.battery_action.ge(3).sum()),
            "charge_permissions_before_outage": int(before.allow_grid_charging.sum()),
            "outage_discharge_kwh": out.battery_discharge_kwh.sum(), "outage_pv_kwh": out.pv_generation_kwh.sum(),
            "outage_load_kwh": out.load_kwh.sum(), "outage_unmet_kwh": out.unmet_load_kwh.sum(),
            "outage_coverage": out.load_served_kwh.sum()/out.load_kwh.sum(), "fade_kwh": day.battery_fade_kwh.sum(),
        })
    return pd.DataFrame(records)


def policy_probes(models, frames, inputs):
    """Apply frozen score functions to the same observed states without stepping the simulator."""
    rows = []
    for source, features in inputs.items():
        for scorer, model in models.items():
            if not (source == scorer or (source.startswith("double_dqn") and scorer.startswith("double_dqn"))):
                continue
            frame = frames[source]
            for agent, data in features.items():
                values = model.scores(agent, data)
                for index, scores in enumerate(values):
                    action = int(scores.argmax())
                    ordered = np.sort(scores)
                    rows.append({
                        "state_source": source, "scoring_checkpoint": scorer, "agent": agent,
                        "timestamp_utc": frame.timestamp_utc.iloc[index],
                        "timestamp_local": frame.timestamp_local.iloc[index], "soc": frame.soc_before.iloc[index],
                        "grid_available": frame.grid_available.iloc[index], "action": action,
                        "action_label": action_label(agent, action), "score_margin": ordered[-1] - ordered[-2],
                        **{f"score_{i}": score for i, score in enumerate(scores)},
                    })
    return pd.DataFrame(rows)


def plot_replay(frames, output):
    subset = {name: frame for name, frame in frames.items() if name.startswith("double_dqn")}
    fig, (soc_ax, unmet_ax) = plt.subplots(2, 1, figsize=(12, 6.8), sharex=True, layout="constrained")
    for name, frame in subset.items():
        time = frame.timestamp_local
        label = f"Seed {name[-2:]}"
        soc_ax.step(time, frame.soc_before * 100, where="post", label=label)
        unmet_ax.step(time, frame.unmet_load_kwh, where="post", label=label)
    for _, run in next(iter(subset.values())).loc[lambda f: f.grid_available.eq(0)].groupby(
        lambda idx: next(iter(subset.values())).timestamp_local.loc[idx].date()
    ):
        start, end = run.timestamp_local.min(), run.timestamp_local.max() + pd.Timedelta(hours=1)
        for ax in (soc_ax, unmet_ax):
            ax.axvspan(start, end, color="#8d9aad", alpha=0.2)
    soc_ax.set_ylabel("Opening hourly SOC (%)")
    soc_ax.legend(loc="upper right")
    unmet_ax.set_ylabel("Unmet electricity demand (kWh)")
    unmet_ax.xaxis.set_major_locator(mdates.DayLocator(tz=TZ))
    unmet_ax.xaxis.set_major_formatter(mdates.DateFormatter("%d Jan", tz=TZ))
    unmet_ax.set_xlabel("Local time in Europe/Berlin")
    for ax in (soc_ax, unmet_ax):
        ax.grid(alpha=0.18)
    fig.savefig(output / "soc_and_unmet_load.png", dpi=170)
    plt.close(fig)


def saved_context(episodes, frame, output):
    relevant = episodes.loc[episodes.block.eq(BLOCK) & episodes.controller.str.startswith(("double_dqn", "mappo"))]
    relevant[["controller", "condition", "hours", "outage_load_kwh", "outage_unmet_kwh", "outage_served_fraction",
              "battery_fade_kwh", "net_energy_cost_eur"]].to_csv(output / "same_block_saved_stage_d_context.csv", index=False)
    hourly = load_hourly().loc[pd.DatetimeIndex(frame.timestamp_utc)]
    flags = ["pv_interpolated", "meter_interpolated", "ci_filled", "day_copied_from_prior"]
    hourly[["local_date", *flags, "day_valid", "split"]].to_csv(output / "failing_block_data_quality.csv")
    day_index = load_day_index()
    train = day_index.loc[day_index.split.eq("train")].copy()
    winter = pd.to_datetime(train.local_date).dt.month.isin([12, 1, 2])
    records = []
    for name, group in (("training_all", train), ("training_winter", train.loc[winter]),
                        ("failing_block", day_index.loc[day_index.local_date.isin(hourly.local_date)])):
        for key in ("load_kwh", "pv_kwh"):
            records.append({"sample": name, "metric": key, "days": len(group), "mean": group[key].mean(),
                            "min": group[key].min(), "max": group[key].max()})
    pd.DataFrame(records).to_csv(output / "training_weather_context.csv", index=False)
    diagnostics = ROOT / "artifacts/person2/model_excellence/stage_a_2026-12-14/retained_training_diagnostics.csv"
    pd.read_csv(diagnostics).to_csv(output / "retained_training_diagnostics.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    before = hashes()
    frozen = json.loads((SOURCE / "frozen_protocol.json").read_text(encoding="utf-8"))
    if before != frozen["protected_sha256_before"] or input_checksums() != frozen["input_sha256"]:
        raise ValueError("Stage D checkpoint or data identity changed")
    for relative in ("configs/person2/reward.yaml", "configs/person2/final_optimization.yaml",
                     "src/aem/simulator.py", "src/aem/rl/environment.py", "src/aem/model_excellence.py"):
        if digest(ROOT / relative) != frozen["file_sha256"][relative]:
            raise ValueError(f"Frozen Stage D input changed: {relative}")
    records = json.loads((SOURCE / "reserved_scenario_manifest.json").read_text(encoding="utf-8"))
    record, = (row for row in records if (row["case"], row["block"]) == (CASE, BLOCK))
    settings = record["settings"]
    scenario = ReservedScenario(
        name=CASE, description="Exact saved Stage D failure block", split="test",
        eligible_days=tuple(record["dates"]), initial_soc=settings["initial_soc"],
        initial_capacity_fraction=settings["initial_capacity_fraction"],
        windows=tuple(tuple(window) for window in record["outage_windows_utc"]),
        overrides={"pv": {"scale": settings["pv_scale"]}, "demand": {"scale": settings["demand_scale"]}},
    )
    saved = pd.read_csv(SOURCE / "hourly" / f"{CASE}.csv.gz").loc[lambda data: data.block.eq(BLOCK)]
    episodes = pd.read_csv(SOURCE / "episode_metrics.csv")
    summary = episodes.loc[episodes.condition.eq(CASE) & episodes.block.eq(BLOCK)].set_index("controller")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "manifest.json", {"case": record, "checkpoint_sha256_before": before,
                                          "training_transitions": 0, "new_scenarios": 0})
    try:
        torch.set_num_threads(1)
        models, frames, inputs = {}, {}, {}
        aggregate, daily = [], []
        reward = Reward.load()
        for family in ("double_dqn", "mappo"):
            for seed in SEEDS:
                name = f"{family}_seed{seed}"
                model, metadata = load_checkpoint(SELECTED / "checkpoints" / f"{name}.pt")
                if (metadata["algorithm"], metadata["seed"], metadata["reward_config"]) != (family, seed, asdict(reward)):
                    raise ValueError(f"Unexpected policy metadata for {name}")
                frame, obs, residual = replay(scenario, reward, model)
                coverage, raw_delta = compare_saved(frame, saved.loc[saved.controller.eq(name)], summary.loc[name])
                models[name], frames[name], inputs[name] = model, frame, obs
                aggregate.append({"controller": name, "checkpoint_step": metadata["step"],
                                  "reproduced_coverage": coverage, "max_saved_numeric_delta": raw_delta,
                                  "max_physical_residual": residual, **summarize_trace(frame)})
                daily.append(summarize_days(frame).assign(controller=name))
                frame.to_csv(output / f"{name}_hourly.csv", index=False)
        pd.DataFrame(aggregate).to_csv(output / "seed_reproduction.csv", index=False)
        pd.concat(daily, ignore_index=True).to_csv(output / "daily_outage_trace.csv", index=False)
        policy_probes(models, frames, inputs).to_csv(output / "same_state_policy_scores.csv", index=False)
        failed = frames["double_dqn_seed29"]
        pd.concat([pd.DataFrame(inputs["double_dqn_seed29"][agent], columns=FEATURES[agent])
                   .add_prefix(f"{agent}_") for agent in AGENTS], axis=1).assign(
            timestamp_utc=failed.timestamp_utc).to_csv(output / "seed29_encoded_observations.csv", index=False)
        saved_context(episodes, failed, output)
        plot_replay(frames, output)
        print(f"Exact Seed 29 outage coverage: {aggregate[1]['reproduced_coverage']:.9%}")
    finally:
        after = hashes()
        if before != after:
            raise AssertionError("Protected checkpoint hashes changed")
        write_json(output / "checkpoint_sha256_after.json", after)


if __name__ == "__main__":
    main()
