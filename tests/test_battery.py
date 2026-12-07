"""Unit tests of the battery model (no data needed)."""
import math

import numpy as np
import pytest

from aem.config import BatteryParams
from aem.models.battery import Battery


def test_one_way_efficiencies_reproduce_round_trip():
    p = BatteryParams(round_trip_efficiency=0.9)
    assert math.isclose(p.charge_efficiency * p.discharge_efficiency, 0.9)


def test_charge_updates_energy_with_efficiency():
    b = Battery(BatteryParams(), initial_soc=0.5)
    e0 = b.state.energy_kwh
    r = b.step(2.0, 0.0)
    assert math.isclose(b.state.energy_kwh, e0 + 2.0 * math.sqrt(0.9), rel_tol=1e-12)
    assert math.isclose(r.conversion_loss_kwh, 2.0 * (1 - math.sqrt(0.9)), rel_tol=1e-9)


def test_discharge_updates_energy_with_efficiency_and_fade():
    p = BatteryParams()
    b = Battery(p, initial_soc=0.5)
    e0, c0 = b.state.energy_kwh, b.state.capacity_kwh
    b.step(0.0, 3.0)
    assert math.isclose(b.state.energy_kwh, e0 - 3.0 / math.sqrt(0.9), rel_tol=1e-12)
    assert math.isclose(c0 - b.state.capacity_kwh, 3.0 * p.fade_kwh_per_kwh_throughput, rel_tol=1e-12)


def test_round_trip_returns_rte_fraction():
    b = Battery(BatteryParams(), initial_soc=0.0)
    b.step(5.0, 0.0)
    stored = b.state.energy_kwh
    out = 0.0
    while b.max_discharge_kw() > 1e-12:
        d = b.max_discharge_kw()
        b.step(0.0, d)
        out += d
    assert math.isclose(out / 5.0, 0.9, rel_tol=1e-9)
    assert stored > 0


def test_simultaneous_charge_discharge_rejected():
    b = Battery(BatteryParams())
    with pytest.raises(ValueError):
        b.step(1.0, 1.0)


def test_infeasible_power_rejected():
    b = Battery(BatteryParams(), initial_soc=0.99)
    with pytest.raises(ValueError):
        b.step(5.0, 0.0)          # would overfill
    with pytest.raises(ValueError):
        b.step(0.0, 6.0)          # above power rating


@pytest.mark.parametrize("soc0", [0.0, 0.3, 1.0])
def test_limits_respect_soc_bounds(soc0):
    p = BatteryParams(soc_min=0.1, soc_max=0.9)
    b = Battery(p, initial_soc=min(max(soc0, 0.1), 0.9))
    rng = np.random.default_rng(0)
    for _ in range(500):
        if rng.random() < 0.5:
            b.step(b.max_charge_kw() * rng.random(), 0.0)
        else:
            b.step(0.0, b.max_discharge_kw() * rng.random())
        assert p.soc_min - 1e-9 <= b.soc <= p.soc_max + 1e-9


def test_max_power_never_exceeds_rating():
    b = Battery(BatteryParams(), initial_soc=0.5)
    assert b.max_charge_kw() <= 5.0 and b.max_discharge_kw() <= 5.0


def test_full_battery_cannot_charge_empty_cannot_discharge():
    assert Battery(BatteryParams(), initial_soc=1.0).max_charge_kw() == 0.0
    assert Battery(BatteryParams(), initial_soc=0.0).max_discharge_kw() == 0.0


def test_battery_internal_energy_balance_closes():
    b = Battery(BatteryParams(self_discharge_per_hour=0.001), initial_soc=0.4)
    rng = np.random.default_rng(1)
    for _ in range(300):
        if rng.random() < 0.5:
            r = b.step(b.max_charge_kw() * rng.random(), 0.0)
        else:
            r = b.step(0.0, b.max_discharge_kw() * rng.random())
        lhs = r.energy_after_kwh
        rhs = r.energy_before_kwh - r.self_discharge_kwh + r.charge_kwh - r.discharge_kwh - r.conversion_loss_kwh
        assert abs(lhs - rhs) < 1e-12
        assert r.conversion_loss_kwh >= -1e-12


def test_warranty_calibration_of_fade():
    p = BatteryParams()
    # after the full warranty throughput the capacity is at the EOL fraction
    assert math.isclose(p.usable_capacity_kwh - p.warranty_throughput_kwh * p.fade_kwh_per_kwh_throughput,
                        p.eol_capacity_fraction * p.usable_capacity_kwh)


def test_invalid_parameters_rejected():
    with pytest.raises(ValueError):
        BatteryParams(round_trip_efficiency=1.2)
    with pytest.raises(ValueError):
        BatteryParams(soc_min=0.8, soc_max=0.2)
    with pytest.raises(ValueError):
        Battery(BatteryParams(soc_min=0.2), initial_soc=0.1)


def test_degradation_cost_methods_are_consistent():
    """Issue A: the two monetisation conventions differ exactly by the end-of-life fraction."""
    a = BatteryParams()
    b = BatteryParams(degradation_cost_method="capacity_loss_value")
    assert math.isclose(a.degradation_cost_eur_per_kwh_throughput, 1300 * 13.5 / 37800)
    assert math.isclose(b.degradation_cost_eur_per_kwh_throughput, 1300 * (1 - 0.8) * 13.5 / 37800)
    assert math.isclose(b.degradation_cost_eur_per_kwh_throughput,
                        a.degradation_cost_eur_per_kwh_throughput * (1 - a.eol_capacity_fraction))
    with pytest.raises(ValueError):
        BatteryParams(degradation_cost_method="free")


def test_fade_only_from_discharge_throughput():
    """Warranty throughput is measured at the AC output: charging alone must not fade capacity."""
    b = Battery(BatteryParams(), initial_soc=0.0)
    b.step(5.0, 0.0)
    assert b.state.capacity_kwh == 13.5 and b.state.cumulative_fade_kwh == 0.0
