"""Scenario configuration: which days to simulate and how the system is modified.

    sc = load_scenario("base_train")
    sim = sc.make_simulator()
    for start_date in sc.episode_starts():
        obs = sc.reset(sim, start_date)
        ...
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from aem.config import DEFAULT_SCENARIO_CONFIG, DEFAULT_SYSTEM_CONFIG, deep_update, load_system_config, load_yaml
from aem.dataset import TZ, load_day_index, load_hourly
from aem.simulator import EnergySystemSimulator


@dataclass(frozen=True)
class Scenario:
    name: str
    description: str
    split: str
    split_column: str = "split"
    days_per_episode: int = 1
    initial_soc: float = 0.5
    initial_capacity_fraction: float = 1.0
    overrides: dict[str, Any] = field(default_factory=dict)
    outage: dict[str, Any] | None = None
    transform: dict[str, Any] | None = None
    system_config_path: Path = DEFAULT_SYSTEM_CONFIG
    dataset_path: Path | None = None
    day_index_path: Path | None = None
    outage_mask_fn: Any = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        if self.days_per_episode < 1:
            raise ValueError("Scenario episode length must be positive")

    # ---- days -------------------------------------------------------------------------
    def days(self) -> list[str]:
        di = load_day_index(self.day_index_path) if self.day_index_path else load_day_index()
        if self.split == "all":
            sel = di[di["valid"]]
        else:
            sel = di[di[self.split_column] == self.split]
        return sel["local_date"].tolist()

    def episode_starts(self) -> list[str]:
        """Start dates of episodes made of ``days_per_episode`` consecutive days in this split."""
        days = self.days()
        if self.days_per_episode == 1:
            return days
        ds = pd.to_datetime(pd.Series(days))
        dayset = set(days)
        starts = []
        for d in ds:
            seq = [(d + pd.Timedelta(days=k)).strftime("%Y-%m-%d") for k in range(self.days_per_episode)]
            if all(s in dayset for s in seq):
                starts.append(seq[0])
        return starts

    # ---- simulator ----------------------------------------------------------------------
    def system_config(self):
        return load_system_config(self.system_config_path, self.overrides)

    def _outage_fn(self):
        if not self.outage:
            return None
        h0, dur, every = int(self.outage["start_hour_local"]), int(self.outage["duration_h"]), int(self.outage.get("every_n_days", 1))

        def mask(index_utc: pd.DatetimeIndex) -> np.ndarray:
            loc = index_utc.tz_convert(TZ)
            day_no = (loc.normalize().tz_localize(None) - pd.Timestamp("2016-01-01")).days
            hours = (loc.hour - h0) % 24
            return np.asarray((hours < dur) & (day_no % every == 0))
        return mask

    def _transform_fn(self):
        if not self.transform:
            return None
        k = float(self.transform.get("spot_deviation_factor", 1.0))

        def tf(df: pd.DataFrame) -> pd.DataFrame:
            out = df.copy()
            daily_mean = out.groupby("local_date")["spot_price_eur_per_mwh"].transform("mean")
            out["spot_price_eur_per_mwh"] = daily_mean + k * (out["spot_price_eur_per_mwh"] - daily_mean)
            return out
        return tf

    def make_simulator(self, expose_oracle: bool = False, *,
                       outage_control: str | None = None) -> EnergySystemSimulator:
        return EnergySystemSimulator(
            self.system_config(),
            outage_mask_fn=self.outage_mask_fn if self.outage_mask_fn is not None else self._outage_fn(),
            exogenous_transform=self._transform_fn(), expose_oracle=expose_oracle,
            outage_control=outage_control,
            dataset=load_hourly(self.dataset_path) if self.dataset_path else None)

    def contiguous_blocks(self) -> list[list[str]]:
        """This split's days grouped into runs of consecutive calendar days.

        Use for evaluation with SOC carried across midnight inside a block; a new block means
        excluded (unobserved) days lie in between, so the battery state must be re-initialised.
        """
        blocks: list[list[str]] = []
        prev = None
        for d in self.days():
            if prev is not None and (pd.Timestamp(d) - pd.Timestamp(prev)).days == 1:
                blocks[-1].append(d)
            else:
                blocks.append([d])
            prev = d
        return blocks

    def reset(self, sim: EnergySystemSimulator, start_date: str, initial_soc: float | None = None) -> dict:
        cap = self.initial_capacity_fraction * sim.cfg.battery.usable_capacity_kwh
        return sim.reset(local_date=start_date, n_days=self.days_per_episode,
                         initial_soc=self.initial_soc if initial_soc is None else initial_soc,
                         initial_capacity_kwh=cap)


def _scenario_table(path: Path = DEFAULT_SCENARIO_CONFIG) -> tuple[dict, dict]:
    y = load_yaml(path)
    return y.get("defaults", {}), y["scenarios"]


def list_scenarios(path: Path = DEFAULT_SCENARIO_CONFIG) -> dict[str, str]:
    _, sc = _scenario_table(path)
    return {k: v.get("description", "") for k, v in sc.items()}


def load_scenario(name: str, path: Path = DEFAULT_SCENARIO_CONFIG) -> Scenario:
    defaults, table = _scenario_table(path)
    if name not in table:
        raise KeyError(f"unknown scenario {name!r}; available: {sorted(table)}")
    d = deep_update(defaults, table[name])
    return Scenario(name=name, description=d.get("description", ""), split=d["split"],
                    split_column=d.get("split_column", "split"), days_per_episode=int(d.get("days_per_episode", 1)),
                    initial_soc=float(d.get("initial_soc", 0.5)),
                    initial_capacity_fraction=float(d.get("initial_capacity_fraction", 1.0)),
                    overrides=d.get("overrides", {}) or {}, outage=d.get("outage"), transform=d.get("transform"))
