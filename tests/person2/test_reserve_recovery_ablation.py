from aem.config import load_system_config
from aem.rl.reserve_recovery import ReserveRecovery
from aem.rl.reserve_recovery_ablation import RecoveryOnly, ReserveOnly
from aem.simulator import ControlAction


def state(soc, *, connected=True):
    return {"soc": soc, "battery_energy_kwh": 13.5 * soc, "battery_capacity_kwh": 13.5,
            "grid_available": connected, "max_charge_kw": 5.0, "load_prev_kwh": 1.0, "pv_prev_kwh": 0.0}


def test_reserve_arm_caps_discharge_but_does_not_request_recovery():
    cfg = load_system_config()
    reserve = ReserveOnly(cfg, 0.35, 0.50)
    combined = ReserveRecovery(cfg, 0.35, 0.50)
    request = ControlAction(-5.0, allow_grid_charging=False, allow_export=False)
    assert reserve.decide(request, state(0.4)) == combined.decide(request, state(0.4))
    protected = reserve.decide(request, state(0.3))
    assert protected.reason == "reserve_protection" and protected.command.battery_power_kw == 0
    assert not protected.recovering and not protected.command.allow_grid_charging
    assert reserve.decide(request, state(0.3, connected=False)).command == request


def test_recovery_arm_preserves_combined_hysteresis_without_reserve_caps():
    cfg = load_system_config()
    recovery = RecoveryOnly(cfg, 0.35, 0.50)
    combined = ReserveRecovery(cfg, 0.35, 0.50)
    request = ControlAction(-5.0, allow_grid_charging=False, allow_export=False)
    assert recovery.decide(request, state(0.4)).command == request
    assert combined.decide(request, state(0.4)).command != request
    for soc in (0.34, 0.40, 0.49):
        decision = recovery.decide(request, state(soc))
        assert decision == combined.decide(request, state(soc))
        assert decision.reason == "grid_recovery"
        assert 0 < decision.command.battery_power_kw <= 5
    assert recovery.decide(request, state(0.5)).command == request
    assert recovery.decide(request, state(0.45)).command == request
    assert recovery.decide(request, state(0.3, connected=False)).command == request
