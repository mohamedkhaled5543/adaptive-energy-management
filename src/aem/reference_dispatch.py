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
    """Follows the current-hour net load, as a local inverter measuring the house bus in real
    time does. It therefore reads ground truth via ``sim.ground_truth()``; this is physically
    realisable for a local controller but is NOT an information set for an hourly RL agent."""
    gt = sim.ground_truth()
    net = gt["oracle_pv_kwh"] - gt["oracle_load_kwh"]
    return ControlAction(battery_power_kw=net / sim.dt, allow_grid_charging=False)
