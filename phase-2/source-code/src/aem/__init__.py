"""Adaptive Energy Management — Person 1 package: real-world data pipeline and
physical PV-battery-grid-demand simulator.

Public entry points::

    from aem import EnergySystemSimulator, ControlAction, load_scenario
"""
from __future__ import annotations

__version__ = "1.0.0"

_LAZY = {
    "EnergySystemSimulator": "aem.simulator",
    "ControlAction": "aem.simulator",
    "StepResult": "aem.simulator",
    "Scenario": "aem.scenarios",
    "load_scenario": "aem.scenarios",
    "list_scenarios": "aem.scenarios",
    "load_system_config": "aem.config",
}


def __getattr__(name: str):  # lazy imports keep `import aem.data...` light
    if name in _LAZY:
        import importlib

        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(name)


__all__ = list(_LAZY)
