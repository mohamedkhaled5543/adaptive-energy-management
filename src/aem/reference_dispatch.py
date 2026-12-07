"""Two transparent rule-based dispatch rules used ONLY to validate the physics of the
simulator (Person 1). They are not the project's evaluation baselines (Person 3 owns
those) and contain no learning.

idle_policy              battery never used -> must reproduce the measured household meters
self_consumption_policy  charge on PV surplus, discharge on deficit (classic home-storage rule)
"""
from __future__ import annotations

from aem.simulator import ControlAction


def idle_policy(sim, obs) -> ControlAction:
    return ControlAction(battery_power_kw=0.0)


def self_consumption_policy(sim, obs) -> ControlAction:
    """Uses the current-hour (oracle) PV and load, as a local inverter measuring the bus would."""
    net = obs["oracle_pv_kwh"] - obs["oracle_load_kwh"]
    return ControlAction(battery_power_kw=net / sim.dt, allow_grid_charging=False)
