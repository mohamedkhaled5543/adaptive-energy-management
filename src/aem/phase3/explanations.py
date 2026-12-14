"""Rule-based explanations of actual agent decisions (third XAI method).

The quantitative XAI methods (context-matched feature-group substitution and
counterfactual search, in :mod:`aem.rl.xai`) measure how sensitive a trained
policy is to its inputs.  This module complements them with a transparent,
human-readable account of one concrete decision: what each agent chose, how
strongly the model preferred it (score margin), and which observed conditions
are consistent with that choice.  Reasons are labelled as *consistent with*
the decision, never as proof of the network's internal cause.
"""
from __future__ import annotations

import math

from aem.rl.actions import GRID_CATALOG, action_label


def _finite(value, default=None):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def rule_based_explanation(observation: dict, action: dict, scores: dict | None = None) -> dict:
    """Explain one joint Battery+Grid decision from causal observations.

    ``observation`` is the raw public observation (pre-encoding), ``action``
    maps ``battery``/``grid`` to discrete action indices, and ``scores``
    optionally maps each agent to its model scores (logits or Q-values).
    """
    soc = _finite(observation.get("soc"), 0.0)
    price = _finite(observation.get("import_price_eur_per_kwh"))
    export_price = _finite(observation.get("export_price_eur_per_kwh"))
    pv_prev = _finite(observation.get("pv_prev_kwh"))
    load_prev = _finite(observation.get("load_prev_kwh"))
    grid_available = bool(observation.get("grid_available", True))
    hour = observation.get("hour_of_day")

    battery_action = int(action["battery"])
    grid_action = int(action["grid"])
    curtailment, grid_charge, export = GRID_CATALOG[grid_action]

    reasons = []
    if not grid_available:
        reasons.append("Grid is unavailable (synthetic outage): export and grid charging are "
                       "physically disabled, so only the Battery Agent's setpoint can act.")
        if battery_action < 2:
            reasons.append(f"Battery discharges at SOC {soc:.0%}, consistent with serving local "
                           "demand that PV and the grid cannot cover during the outage.")
        elif battery_action > 2:
            reasons.append(f"Battery charges at SOC {soc:.0%} during the outage, consistent with "
                           "storing local PV surplus for later outage hours.")
        else:
            reasons.append(f"Battery idles at SOC {soc:.0%} during the outage, preserving stored "
                           "energy (or because discharge headroom/demand is limited).")
    else:
        if battery_action > 2:
            reasons.append(f"Battery charges at SOC {soc:.0%}"
                           + (f" with import price {price:.3f} EUR/kWh" if price is not None else "")
                           + ", consistent with storing PV surplus or buying before a "
                             "higher-price period.")
        elif battery_action < 2:
            reasons.append(f"Battery discharges at SOC {soc:.0%}"
                           + (f" with import price {price:.3f} EUR/kWh" if price is not None else "")
                           + ", consistent with offsetting grid imports and their emissions.")
        else:
            reasons.append(f"Battery idles at SOC {soc:.0%}, consistent with avoiding conversion "
                           "losses and wear when neither charging nor discharging pays.")
        if pv_prev is not None and load_prev is not None:
            balance = pv_prev - load_prev
            reasons.append(f"Previous hour PV minus load was {balance:+.2f} kWh "
                           f"(PV {pv_prev:.2f}, load {load_prev:.2f}), the most recent "
                           "causal signal of surplus or deficit.")
        reasons.append(
            "Grid Agent permits grid charging." if grid_charge else
            "Grid Agent forbids grid charging, so any charging must come from local PV.")
        reasons.append(
            "Grid Agent permits PV export"
            + (f" at {export_price:.3f} EUR/kWh." if export_price is not None else ".")
            if export else
            "Grid Agent forbids export, so surplus PV is stored or curtailed.")
        if curtailment > 0:
            reasons.append(f"Grid Agent voluntarily curtails {curtailment:.0%} of PV, which trades "
                           "export revenue against the curtailment penalty in the reward.")

    margins = {}
    if scores:
        for agent, values in scores.items():
            values = [float(v) for v in values]
            chosen = int(action[agent])
            rivals = [v for i, v in enumerate(values) if i != chosen]
            margins[agent] = values[chosen] - max(rivals) if rivals else 0.0

    return {
        "hour_of_day": hour,
        "soc": soc,
        "grid_available": grid_available,
        "battery_decision": action_label("battery", battery_action),
        "grid_decision": action_label("grid", grid_action),
        "score_margins": margins,
        "reasons": reasons,
        "caveat": ("Rule-based account of conditions consistent with the decision; "
                   "it does not prove the network's internal cause. See the "
                   "feature-importance and counterfactual analyses for measured "
                   "input sensitivity."),
    }
