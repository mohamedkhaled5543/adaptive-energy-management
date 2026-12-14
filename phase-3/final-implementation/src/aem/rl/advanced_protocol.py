"""Dated experiment panels and strictly training-only domain randomization."""
from dataclasses import dataclass, replace
from datetime import date, timedelta

import numpy as np

from aem.config import deep_update
from aem.scenarios import Scenario, load_scenario

from .environment import EnergyEnv
from .evaluation import evaluate_policy


@dataclass(frozen=True)
class DateScenario(Scenario):
    """A scenario restricted to an explicit, fingerprinted list of eligible dates."""

    eligible_days: tuple[str, ...] = ()

    def days(self) -> list[str]:
        return list(self.eligible_days)


def date_partitions(plan):
    result = {}
    for name, rules in plan["input_date_filters"].items():
        dates = load_scenario(f"base_{rules['seasonal_split']}").days()
        result[name] = tuple(day for day in dates if rules.get("from", "") <= day < rules.get("before", "9999"))
        if not result[name]:
            raise ValueError(f"Empty date window: {name}")
    if not max(result["train"]) < min(result["validation"]) <= max(result["validation"]) < min(result["reserved"]):
        raise ValueError("Optimization requires ordered, disjoint date windows")
    return result


def restricted(name, split, days, **changes):
    return DateScenario(name=name, description="Advanced optimization date panel", split=split,
                        eligible_days=tuple(days), **changes)


def physical_variant(scenario, *, pv, load, soc, capacity, outage):
    return replace(scenario, outage=outage, initial_soc=soc, initial_capacity_fraction=capacity,
                   overrides=deep_update(scenario.overrides, {
                       "pv": {"scale": float(pv)}, "demand": {"scale": float(load)},
                   }))


class TrainingEpisodes:
    """Sample dates, domain parameters and outages with separate seeded streams."""

    def __init__(self, config, reward, protocol):
        self.scenario = restricted("optimization_train", "train", protocol["train_days"])
        self.reward = reward
        self.config = config
        self.base = EnergyEnv(self.scenario, reward, max_episode_days=config["max_training_days"],
                              outage_control=config["outage_control"])
        self.starts = tuple(self.base.episodes)
        self.active = self.base
        self.outage_environments = {}
        self.augmentation = protocol.get("augmentation")
        self.outage_start_hours = protocol.get("outage_start_hours")
        if self.outage_start_hours is not None and (
            self.augmentation is not None or not self.outage_start_hours
            or any(type(hour) is not int or not 0 <= hour <= 23 for hour in self.outage_start_hours)
            or len(set(self.outage_start_hours)) != len(self.outage_start_hours)
        ):
            raise ValueError("Training outage hours must be unique local hours and cannot be combined with augmentation")

    @property
    def system_config(self):
        return self.base.system_config

    @property
    def outage_control(self):
        return self.base.outage_control

    def reset(self, *, seed=None):
        if seed is not None:
            streams = np.random.SeedSequence(seed).spawn(3)
            self.date_rng, self.outage_rng, self.domain_rng = map(np.random.default_rng, streams)
        start = self.starts[self.date_rng.integers(len(self.starts))]
        active_outage = self.outage_rng.random() < self.config["training_outage_probability"]

        if self.augmentation is not None:
            ranges = self.augmentation

            def draw(key):
                return float(self.domain_rng.uniform(*ranges[key]))

            start_hour = int(self.domain_rng.integers(24))
            low, high = ranges["outage_duration_hours"]
            duration = int(self.domain_rng.integers(low, high + 1))
            outage = {"start_hour_local": start_hour, "duration_h": duration} if active_outage else None
            scenario = physical_variant(self.scenario, pv=draw("pv_scale"), load=draw("demand_scale"),
                                        soc=draw("soc"), capacity=draw("capacity_fraction"), outage=outage)
            self.active = EnergyEnv(scenario, self.reward, max_episode_days=self.config["max_training_days"],
                                    outage_control=self.outage_control)
        elif active_outage:
            schedule = self.config["outage"]
            hour = (int(self.domain_rng.choice(self.outage_start_hours)) if self.outage_start_hours is not None
                    else schedule["start_hour_local"])
            if hour not in self.outage_environments:
                scenario = replace(self.scenario, outage={**schedule, "start_hour_local": hour})
                self.outage_environments[hour] = EnergyEnv(
                    scenario, self.reward, max_episode_days=self.config["max_training_days"],
                    outage_control=self.outage_control)
            self.active = self.outage_environments[hour]
        else:
            self.active = self.base
        observation, info = self.active.reset(options={"start": start})
        if self.outage_start_hours is not None:
            outage = self.active.scenario.outage
            info["outage_start_hour_local"] = outage["start_hour_local"] if outage else None
        return observation, info

    def step(self, action):
        return self.active.step(action)


def validation_environments(config, reward, days):
    base = restricted("connected", "validation", days)
    evening = replace(base, name="evening", outage=config["outage"])
    stress = physical_variant(replace(base, name="development"), pv=0.8, load=1.15, soc=0.35, capacity=0.85,
                              outage={"start_hour_local": 21, "duration_h": 5})
    return [EnergyEnv(scenario, reward, full_blocks=True, outage_control=config["outage_control"])
            for scenario in (base, evening, stress)]


def validation_score(model, environments):
    rewards, served, unmet = [], 0.0, 0.0
    metrics = {}
    for env in environments:
        _, summary = evaluate_policy(env, model)
        rewards.append(summary["reward_per_hour"])
        served += summary["outage_served_kwh"]
        unmet += summary["outage_unmet_kwh"]
        name = env.scenario.name
        for key in ("reward_per_hour", "hours", "outage_served_kwh", "outage_unmet_kwh"):
            metrics[f"{name}_{key}"] = summary[key]
    if not served + unmet:
        raise ValueError("Validation has no islanded household demand")
    metrics.update(outage_served_fraction=served / (served + unmet), outage_unmet_kwh=unmet,
                   outage_demand_kwh=served + unmet)
    return metrics, float(np.mean(rewards))


def reserved_panel(days, settings):
    """Materialize the reserved intervention draw only after finalists are fixed."""
    base = restricted("connected", "test", days)
    blocks = base.contiguous_blocks()
    rng = np.random.default_rng(settings["schedule_seed"])
    profiles = [("connected", base)]

    for challenge in ("low_soc", "high_soc"):
        for block_index, block in enumerate(blocks):
            # The load/PV/age draw and calendar pattern are shared by every controller.
            def draw(key):
                return float(rng.uniform(*settings[key]))

            low, high = settings["outage_duration_hours"]
            outage = {"start_hour_local": int(rng.integers(24)), "duration_h": int(rng.integers(low, high + 1))}
            scenario = physical_variant(
                replace(base, name=f"{challenge}_{block_index}", eligible_days=tuple(block)),
                pv=draw("low_pv_scale"), load=draw("high_demand_scale"), soc=draw(challenge),
                capacity=draw("aged_capacity_fraction"), outage=outage,
            )
            profiles.append((challenge, scenario))

    for _, scenario in profiles:
        # This also verifies the boundary consulted for the first lagged observation.
        days_in_panel = {date.fromisoformat(day) for day in scenario.days()}
        for block in scenario.contiguous_blocks():
            start = date.fromisoformat(block[0])
            if not all(start + timedelta(days=index) in days_in_panel for index in range(len(block))):
                raise AssertionError("Reserved episode crosses a date gap")
    return profiles
