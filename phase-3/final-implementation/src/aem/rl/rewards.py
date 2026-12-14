"""Common objective for both actor policies and both algorithms."""
from dataclasses import dataclass
from math import isfinite

from aem.config import DEGRADATION_COST_METHODS, PROJECT_ROOT, load_yaml

DEFAULT_REWARD_PATH = PROJECT_ROOT / "configs/person2/reward.yaml"
COMPONENTS = ("operating_cost", "emissions", "unmet_load", "degradation", "curtailment", "infeasibility")


@dataclass(frozen=True)
class Reward:
    degradation_method: str
    terminal_inventory_eur_per_kwh: float
    components: dict
    curtailment_basis: str = "total"

    def __post_init__(self):
        if self.degradation_method not in DEGRADATION_COST_METHODS:
            raise ValueError("Unknown battery degradation convention")
        if self.curtailment_basis not in {"total", "voluntary"}:
            raise ValueError("Unknown curtailment objective")
        if not isfinite(self.terminal_inventory_eur_per_kwh) or self.terminal_inventory_eur_per_kwh < 0:
            raise ValueError("Terminal inventory price must be finite and nonnegative")
        if set(self.components) != set(COMPONENTS):
            raise ValueError("Reward configuration must define all six penalty components")
        for component in self.components.values():
            if (not isfinite(component["scale"]) or component["scale"] <= 0
                    or not isfinite(component["weight"]) or component["weight"] < 0):
                raise ValueError("Reward scales must be positive and weights nonnegative")

    @classmethod
    def load(cls, path=DEFAULT_REWARD_PATH):
        return cls(**load_yaml(path))

    def calculate(self, flows, notes, *, terminal_inventory_delta_ac_kwh=0.0):
        gap = abs(flows["battery_power_requested_kw"] - flows["battery_power_applied_kw"])
        raw = {
            "operating_cost": flows["net_energy_cost_eur"],
            "emissions": flows["import_emissions_kg"],
            "unmet_load": flows["unmet_load_kwh"],
            "degradation": flows["degradation_cost_eur"],
            "curtailment": flows["pv_curtailed_voluntary_kwh" if self.curtailment_basis == "voluntary"
                                 else "pv_curtailed_kwh"],
            "infeasibility": 0.0 if "outage_auto_backup" in notes else gap,
        }
        terms = {key: -value * self.components[key]["weight"] / self.components[key]["scale"]
                 for key, value in raw.items()}
        cost = self.components["operating_cost"]
        terms["terminal_inventory"] = (terminal_inventory_delta_ac_kwh * self.terminal_inventory_eur_per_kwh
                                       * cost["weight"] / cost["scale"])
        return sum(terms.values()), terms
