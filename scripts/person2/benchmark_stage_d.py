"""Freeze the Stage C roster and evaluate the reserved, matched stress matrix."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from functools import partial
from hashlib import file_digest
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from _common import ROOT, write_json
from audit_optimization_round2 import SELECTED
from benchmark_stage_c import play
from run_model_excellence_pilot import hashes
from aem.config import deep_update, load_yaml
from aem.dataset import TZ, day_bounds_utc, load_hourly
from aem.model_excellence import CausalForecast, solve_mpc
from aem.rl.advanced_protocol import DateScenario
from aem.rl.checkpoints import load_checkpoint
from aem.rl.environment import EnergyEnv
from aem.rl.rewards import Reward
from aem.rl.training import input_checksums
from aem.scenarios import load_scenario

PLAN = ROOT / "configs/person2/model_excellence/stage_d_evaluation.yaml"
WORKER = {}


@dataclass(frozen=True)
class ReservedScenario(DateScenario):
    windows: tuple[tuple[str, str], ...] = ()

    def _outage_fn(self):
        intervals = [(pd.Timestamp(start), pd.Timestamp(end)) for start, end in self.windows]

        def mask(index):
            out = np.zeros(len(index), dtype=bool)
            for start, end in intervals:
                out |= (index >= start) & (index < end)
            return out

        return mask


def outage_windows(days, outage, rng):
    """Start outages on local dates; measure durations and clip block tails in UTC."""
    if outage is None:
        return (), None
    hour = (int(rng.choice(outage["start_hour_choices"])) if "start_hour_choices" in outage
            else outage["local_start"])
    stop = day_bounds_utc(days[-1])[1]
    intervals = []
    for day in days[::outage["every_n_days"]]:
        local_start = (pd.Timestamp(day) + pd.Timedelta(hours=hour)).tz_localize(TZ)
        start = local_start.tz_convert("UTC")
        end = min(start + pd.Timedelta(hours=outage["duration_hours"]), stop)
        intervals.append((start.isoformat(), end.isoformat()))
    return tuple(intervals), hour


def build_panel(design, added):
    heldout = load_scenario("base_test")
    if heldout.split != "test" or heldout.split_column != "split":
        raise ValueError("Stage D requires the designated seasonal test split")
    blocks = heldout.contiguous_blocks()
    cases = design["stress_cases"] | added
    if len(cases) != len(design["stress_cases"]) + len(added):
        raise ValueError("Additional cases must preserve the Stage A matrix")
    rng = np.random.default_rng(design["reserved_scenario_rng_seed"])
    panels, manifest = {}, []
    for name, override in cases.items():
        settings = deep_update(design["test_defaults"], override)
        panels[name] = []
        for days in blocks:
            windows, hour = outage_windows(days, settings["outage"], rng)
            panels[name].append(ReservedScenario(
                name=name, description="Stage D fixed reserved condition", split="test",
                eligible_days=tuple(days), initial_soc=settings["initial_soc"],
                initial_capacity_fraction=settings["initial_capacity_fraction"], windows=windows,
                overrides={"pv": {"scale": settings["pv_scale"]}, "demand": {"scale": settings["demand_scale"]}},
            ))
            manifest.append({"case": name, "block": days[0], "dates": days, "settings": settings,
                             "drawn_start_hour_local": hour, "outage_windows_utc": windows})
    return panels, manifest


def init_worker(pilot, roster, output):
    torch.set_num_threads(1)
    reward = Reward.load(ROOT / pilot["reward_config"])
    loaded = {}
    for label, algorithm, seed, _ in roster:
        if seed is None:
            loaded[label] = None
            continue
        path = SELECTED / "checkpoints" / f"{algorithm}_seed{seed}.pt"
        model, meta = load_checkpoint(path)
        if ((meta["algorithm"], meta["seed"]) != (algorithm, seed)
                or meta["reward_config"] != asdict(reward) or meta["experiment"]["input_sha256"] != input_checksums()):
            raise ValueError(f"Retained policy metadata differs from the frozen protocol: {path}")
        loaded[label] = model
    WORKER.update(pilot=pilot, roster=roster, output=output, reward=reward, loaded=loaded,
                  forecast=CausalForecast(load_hourly()),
                  solver=partial(solve_mpc, beam_width=pilot["beam_width"],
                                 time_limit_seconds=pilot["solve_limit_seconds"]))


def run_case(case, scenarios):
    records, frames = [], []
    roster = WORKER["roster"]
    for index, scenario in enumerate(scenarios):
        env = EnergyEnv(scenario, WORKER["reward"], full_blocks=True, outage_control="agent")
        start = scenario.eligible_days[0]
        if tuple(env.episodes) != (start,) or env.scenario.split != "test":
            raise AssertionError("Expected one pre-locked, contiguous test block")
        anchor = None
        for label, family, seed, _ in roster[index % len(roster):] + roster[:index % len(roster)]:
            frame, totals = play(env, start, WORKER["loaded"][label],
                                 WORKER["forecast"] if family in ("rule", "mpc") else None,
                                 WORKER["pilot"], WORKER["solver"] if family == "mpc" else None)
            common = (totals["matched_digest"], tuple(frame.loc[frame.grid_available.eq(0), "timestamp_utc"]))
            if anchor is None:
                anchor = common
                expected = scenario._outage_fn()(pd.DatetimeIndex(frame.timestamp_utc))
                np.testing.assert_array_equal(expected, frame.grid_available.eq(0))
            elif common != anchor:
                raise AssertionError(f"Forecast-independent paired inputs differ in {case}/{start}")
            labels = {"condition": case, "block": start, "controller": label, "family": family, "seed": seed}
            totals.update(
                battery_charge_kwh=frame.battery_charge_kwh.sum(),
                battery_discharge_kwh=frame.battery_discharge_kwh.sum(),
                battery_throughput_kwh=frame.battery_charge_kwh.sum() + frame.battery_discharge_kwh.sum(),
                battery_violations=int(frame.battery_violation.sum()), grid_violations=int(frame.grid_violation.sum()),
                infeasible_commands=int(frame.command_infeasible.sum()),
                solver_fallback_hours=int((frame.solver_status.ne("solved") & frame.solver_status.ne("")).sum()),
                max_decision_ms=float(frame.decision_seconds.max() * 1000),
            )
            records.append({**labels, **totals})
            frames.append(frame.assign(**labels))
    pd.concat(frames, ignore_index=True).to_csv(WORKER["output"] / "hourly" / f"{case}.csv.gz", index=False)
    print(f"{case}: {sum(row['hours'] for row in records):,} matched controller-hours", flush=True)
    return records


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3, 4), default=4)
    args = parser.parse_args()
    from summarize_stage_d import summarize

    started = perf_counter()
    config = load_yaml(PLAN)
    previous_path, design_path = (ROOT / config[key] for key in ("stage_c_manifest", "benchmark_design"))
    previous = json.loads(previous_path.read_text(encoding="utf-8"))
    design = load_yaml(design_path)
    pilot = load_yaml(ROOT / previous["plan"]["pilot_config"])
    protected = hashes()
    inputs = input_checksums()
    if previous["pilot_settings"] != pilot or protected != previous["protected_sha256_before"] or (
        previous["data_sha256"] != inputs
    ):
        raise ValueError("Stage C settings, data or protected checkpoints have changed")
    roster = [item for item in previous["roster"] if item[1] != "mpc_wear"]
    expected = {("idle", None), ("rule", None), ("mpc", None)} | {
        (family, seed) for family, seeds in design["controller_roster"]["retained_training_seeds"].items()
        for seed in seeds
    }
    if len(roster) != 9 or {(row[1], row[2]) for row in roster} != expected or (
        [row[3] for row in roster if row[1] == "mpc"] != [1.0]
    ):
        raise ValueError("Stage D requires the nine primary Stage C policies and the standard MPC")
    output = args.output.resolve()
    (output / "hourly").mkdir(parents=True, exist_ok=False)
    frozen_paths = [PLAN, previous_path, design_path, ROOT / pilot["reward_config"],
                    ROOT / pilot["base_config"], ROOT / previous["plan"]["pilot_config"]]
    frozen_paths += [ROOT / item for item in ("src/aem/model_excellence.py", "src/aem/simulator.py",
                                             "src/aem/rl/environment.py", "scripts/person2/benchmark_stage_c.py",
                                             "scripts/person2/benchmark_stage_d.py", "scripts/person2/summarize_stage_d.py")]
    locked = {path.relative_to(ROOT).as_posix(): digest(path) for path in frozen_paths}
    write_json(output / "frozen_protocol.json", {
        "roster": roster, "pilot_settings": pilot, "input_sha256": inputs, "file_sha256": locked,
        "protected_sha256_before": protected, "additional_cases": config["additional_single_factor_cases"],
        "workers": args.jobs, "scenario_seed": design["reserved_scenario_rng_seed"], "training_transitions": 0,
        "max_controller_hours": config["max_controller_hours"], "primary_inference": {
            "endpoint": "pooled unmet demand", "family": "2 RL families × 3 traditional comparators",
            "family_confidence": config["simultaneous_primary_family_confidence"],
            "method": "season-stratified paired calendar-block percentile bootstrap; Bonferroni",
            "replicates": design["paired_bootstrap_replicates"], "seed": design["paired_bootstrap_rng_seed"],
        },
    })
    try:
        panel, scenarios = build_panel(design, config["additional_single_factor_cases"])
        if {day for case in scenarios for day in case["dates"]}.intersection(
            set(previous["validation_days"]) | set(load_scenario("base_train").days())
        ):
            raise ValueError("Reserved dates overlap the training or validation calendar")
        write_json(output / "reserved_scenario_manifest.json", scenarios)
        hours_per_policy = sum(int((day_bounds_utc(row["dates"][-1])[1] - day_bounds_utc(row["block"])[0])
                                   / pd.Timedelta(hours=1)) for row in scenarios)
        planned = hours_per_policy * len(roster)
        if planned > config["max_controller_hours"]:
            raise ValueError("Stage D exceeds its controller-hour allocation")
        records = []
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=init_worker,
                                 initargs=(pilot, roster, output)) as pool:
            for completed in as_completed([pool.submit(run_case, case, blocks) for case, blocks in panel.items()]):
                records.extend(completed.result())
        blocks = pd.DataFrame(records).sort_values(["controller", "condition", "block"])
        paired = blocks.pivot(index=["condition", "block"], columns="controller", values="matched_digest")
        if paired.shape != (len(scenarios), len(roster)) or paired.isna().any().any() or not (
            paired.nunique(axis=1).eq(1).all() and blocks.hours.sum() == planned
        ):
            raise AssertionError("Reserved roster or matched controller-hour inventory is incomplete")
        blocks.to_csv(output / "episode_metrics.csv", index=False)
        summarize(blocks, output, design, config)
        write_json(output / "completed.json", {
            "controller_hours": int(blocks.hours.sum()), "hours_per_policy": hours_per_policy,
            "case_count": len(panel), "calendar_blocks": int(blocks.block.nunique()), "training_transitions": 0,
            "wall_seconds": perf_counter() - started, "max_physical_residual_kwh": float(blocks.max_physical_residual_kwh.max()),
            "battery_violations": int(blocks.battery_violations.sum()), "grid_violations": int(blocks.grid_violations.sum()),
            "infeasible_commands": int(blocks.infeasible_commands.sum()),
        })
    finally:
        after = hashes()
        if after != protected or any(digest(ROOT / path) != checksum for path, checksum in locked.items()):
            raise AssertionError("Protected checkpoints or frozen inputs changed")
        write_json(output / "protected_sha256_after.json", after)


if __name__ == "__main__":
    main()
