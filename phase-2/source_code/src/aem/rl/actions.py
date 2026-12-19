"""Decision channels owned by the battery and grid agents."""
from itertools import product

from aem.simulator import ControlAction

AGENTS = ("battery", "grid")
BATTERY_LEVELS = (-1.0, -0.5, 0.0, 0.5, 1.0)
BATTERY_LABELS = ("max_discharge", "medium_discharge", "idle", "medium_charge", "max_charge")
GRID_CATALOG = tuple(product((0.0, 0.25), (False, True), (True, False)))
ACTION_COUNTS = {"battery": len(BATTERY_LEVELS), "grid": len(GRID_CATALOG)}


def action_label(agent, index):
    if agent == "battery":
        return BATTERY_LABELS[index]
    curtailment, grid_charge, export = GRID_CATALOG[index]
    return f"curtail={curtailment:g}, grid_charge={grid_charge}, export={export}"


def decode_actions(action, observation):
    level = BATTERY_LEVELS[action["battery"]]
    limit = observation["max_discharge_kw"] if level < 0 else observation["max_charge_kw"]
    curtailment, grid_charge, export = GRID_CATALOG[action["grid"]]
    if not observation["grid_available"]:
        # Preserve rooftop generation for essential load under automatic backup.
        curtailment, grid_charge, export = 0.0, False, False
    return ControlAction(level * limit, curtailment, grid_charge, export)
