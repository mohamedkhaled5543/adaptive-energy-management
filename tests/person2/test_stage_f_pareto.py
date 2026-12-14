import numpy as np
import pandas as pd

from aem.config import PROJECT_ROOT


def test_pareto_allows_ties_and_detects_strict_improvement(monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "scripts/person2"))
    from analyze_stage_f import pareto

    values = np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 3.0], [0.0, 4.0]])
    relation = pareto(values)
    assert not relation.diagonal().any()
    assert not relation[0, 1] and not relation[1, 0]
    assert relation[0, 2] and relation[1, 2]
    assert not relation[3].any() and not relation[:, 3].any()
    np.testing.assert_array_equal(pareto(np.stack([values, values])), np.stack([relation, relation]))


def test_autarky_and_pv_use_enter_pareto_as_benefits(monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT_ROOT / "scripts/person2"))
    from analyze_stage_f import objective_array, pareto

    frame = pd.DataFrame({"net_energy_cost_eur": [5.0, 5.0],
                          "pv_utilization": [0.8, 0.9], "energy_autarky": [0.5, 0.6]})
    relation = pareto(objective_array(frame, list(frame)))
    assert relation[1, 0] and not relation[0, 1]
