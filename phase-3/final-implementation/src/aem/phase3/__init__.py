"""Phase 3 final integration: baselines, statistics, explanations and demo."""

from .baselines import CausalHeuristicController, evaluate_dispatch_controller
from .explanations import rule_based_explanation
from .statistics import paired_bootstrap

__all__ = [
    "CausalHeuristicController",
    "evaluate_dispatch_controller",
    "paired_bootstrap",
    "rule_based_explanation",
]
