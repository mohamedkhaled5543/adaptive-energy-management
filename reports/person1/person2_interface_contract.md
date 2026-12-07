# Person 2 Interface Contract — Energy-System Simulator v1.0

This contract is the only thing Person 2 needs to build the RL environment. Person 2 must **not** modify `src/aem/models/*`, `src/aem/simulator.py` or the data pipeline; any change request goes back through Person 1's code and tests.

## 1. Installation and loading

```bash
pip install -r requirements.txt          # numpy, pandas, pyyaml, matplotlib, pytest
python scripts/build_dataset.py          # only if data/processed/ is missing (it is shipped)
python -m pytest -q                      # 41 tests must pass before integration
```
```python
import sys; sys.path.insert(0, "src")            # or: pip install -e .
from aem import EnergySystemSimulator, ControlAction, load_scenario, list_scenarios

sc  = load_scenario("base_train")                # see Section 8
sim = sc.make_simulator()                        # EnergySystemSimulator with scenario overrides
obs = sc.reset(sim, sc.episode_starts()[0])      # dict, Section 3
res = sim.step(ControlAction(battery_power_kw=2.0))
res.observation, res.flows, res.done, res.info
```

## 2. Time-step definition
* One step = **1 hour**. Energies are kWh per step; for 1 h steps kWh ≡ average kW.
* An episode is `n_days` whole **local** calendar days (Europe/Berlin): 24 steps, or 23/25 on DST days. `sim.horizon` gives the length.
* Step *t* covers the UTC interval `[obs["timestamp_utc"], +1 h)`.
* Only quality-checked days can be simulated (`reset` raises `ValueError` otherwise).

## 3. Observations (`sim.observe()` / `StepResult.observation`, a `dict`)

Available **before** choosing the action for hour *t*:

| Key | Type / unit | Information status |
|---|---|---|
| `t`, `horizon` | int | step index in episode, episode length |
| `timestamp_utc`, `timestamp_local` | `pd.Timestamp` | – |
| `hour_of_day` 0–23, `day_of_week` 0–6 (Mon=0), `month` 1–12, `day_of_year`, `is_weekend` | int / bool | calendar (always known) |
| `soc` | 0–1 | battery state (known) |
| `battery_energy_kwh`, `battery_capacity_kwh` | kWh | known |
| `max_charge_kw`, `max_discharge_kw` | kW | feasible limits this hour given SOC (known) |
| `spot_price_eur_per_mwh`, `import_price_eur_per_kwh`, `export_price_eur_per_kwh` | €/MWh, €/kWh | **known in advance** (day-ahead auction) |
| `grid_available` | bool | known (outage scenarios) |
| `pv_prev_kwh`, `load_prev_kwh`, `carbon_intensity_prev_kg_per_kwh` | kWh, kg/kWh | realised previous hour (known; NaN at t=0) |
| `oracle_pv_kwh`, `oracle_load_kwh`, `oracle_carbon_intensity_kg_per_kwh` | kWh, kg/kWh | **current hour actuals = perfect forecast.** Use only as a declared modelling assumption. |

Helper: `sim.known_prices_ahead(n)` → `np.ndarray` of import prices for hours t…t+n−1; entries not yet published by the 12:45 CET day-ahead auction (or beyond the episode) are `NaN`. At local hour < 13 prices are known until the end of today, otherwise until the end of tomorrow.

Recommended normalisation constants (from valid data): PV max 8.8 kWh/h, load max 5.6 kWh/h, import price 0.16–0.45 €/kWh, CI 0.12–0.65 kg/kWh, battery 13.5 kWh / 5 kW.

## 4. Control inputs (`ControlAction`)

| Field | Type / range | Meaning |
|---|---|---|
| `battery_power_kw` | float, any finite value | requested AC battery power: **+ charge, − discharge**. Clipped by the simulator to physics; never raises for out-of-range values. |
| `pv_curtailment` | float [0, 1] | fraction of PV deliberately not used (e.g. at negative export prices) |
| `allow_grid_charging` | `None` (system default = True) / bool | whether charging may draw from the grid this hour |
| `allow_export` | bool (default True) | whether surplus may be fed into the grid; if False surplus is curtailed |

These four inputs give at least two separable decision channels (battery set-point vs grid-interaction switches) that Person 2 may assign to different agents. Discrete action spaces can be mapped onto `battery_power_kw` (e.g. {−5, −2.5, 0, +2.5, +5} kW).

## 5. Step behaviour (physics, deterministic)
1. PV available = PV × (1 − `pv_curtailment`).
2. Battery set-point clipped to: 5 kW rating, SOC headroom/energy (with √0.9 efficiency each way), no grid charging if not allowed, no battery export (discharge ≤ remaining load).
3. Net demand > 0 → grid import (connection limit 43.5 kW; grid charging reduced before any load is shed) → remainder = `unmet_load_kwh`. Net demand < 0 → export if allowed (limit 43.5 kW) → remainder = forced curtailment.
4. Battery update: efficiency, self-discharge (0 by default), capacity fade.
5. Accounting: costs, emissions, flow attribution; energy-balance residual asserted ≤ 1e-9 kWh.
Outage hours (`grid_available=False`): import = export = 0; the inverter automatically serves load from PV/battery and ignores the battery set-point (`info["notes"]` contains `outage_auto_backup`).
`res.flows["battery_power_applied_kw"]` vs `battery_power_requested_kw` and `info["notes"]` (e.g. `battery_setpoint_clipped`) tell the agent when an action was infeasible — usable for an action-feasibility penalty.

## 6. Reset behaviour
```python
sim.reset(local_date="2017-03-29", n_days=1, initial_soc=0.5, initial_capacity_kwh=None)
sim.reset(start=pd.Timestamp("2017-03-28T22:00Z"), horizon_hours=48, initial_soc=0.5)
sc.reset(sim, start_date)          # applies the scenario's initial SOC / aged capacity
```
* Resets battery (SOC, capacity), clears `sim.history`, returns the first observation.
* Deterministic: same arguments → identical trajectory.
* After the last step `res.done` is True; the returned observation repeats the last hour's time features with the final SOC (terminal state). Calling `step` again raises `RuntimeError`.
* **Required design decision for Person 2 (validation report §3.3):** daily episodes that start at a fixed SOC and ignore energy left at midnight make storage look harmful (7.4 kWh left unused per day on average). Use one of: random `initial_soc` + a terminal value for stored energy, SOC carried to the next consecutive day, or multi-day episodes (`weekly_train`). Consecutive valid days are available via `Scenario.episode_starts()` with `days_per_episode > 1`.

## 7. Outputs and reward-related quantities (`StepResult.flows`, per step)
Full list in `data_dictionary.md` §5. Most relevant for rewards:

| Objective | Quantity | Unit |
|---|---|---|
| Operating cost | `net_energy_cost_eur` (= `import_cost_eur` − `export_revenue_eur`) | € |
| Emissions | `import_emissions_kg` | kg CO2 |
| Reliability | `unmet_load_kwh` | kWh |
| Renewable utilisation | `pv_used_kwh`, `pv_curtailed_kwh`, `pv_to_load_kwh`, `pv_to_battery_kwh` | kWh |
| Grid dependency | `grid_import_kwh`, `grid_to_load_kwh`, `grid_to_battery_kwh` | kWh |
| Battery wear | `battery_discharge_kwh`, `battery_fade_kwh`, `degradation_cost_eur` | kWh, € |
| Battery losses | `battery_conversion_loss_kwh` | kWh |
| Feasibility | `battery_power_requested_kw − battery_power_applied_kw` | kW |

Notes: `degradation_cost_eur` = 0.464 € per kWh discharged (warranty-bound, 2017 prices) is **not** included in `net_energy_cost_eur`; at this value it exceeds the typical self-consumption spread (~0.17 €/kWh), so including it at full weight drives a cost-optimal agent to barely use the battery. Weighting is Person 2's documented choice. Episode summaries: `sim.history_frame()` (pandas DataFrame, one row per step).

## 8. Scenarios (`configs/scenarios.yaml`)
| Name | Use |
|---|---|
| `base_train` (305 days), `base_validation` (100), `base_test` (99) | default seasonal weekly-block split, 2016–2017 |
| `chrono_train` (182) / `chrono_test` (247) | year-ahead protocol (train 2016 → test 2017) |
| `weekly_train` | 7-day episodes of consecutive training days |
| `flat_tariff_test`, `spot_export_test` | tariff robustness |
| `pv_low_test`, `pv_high_test`, `load_high_test` | sizing / demand sensitivity |
| `battery_aged_test`, `battery_reserve_test` | battery condition / backup reserve |
| `outage_stress_test`, `price_volatility_test` | **synthetic** stress tests (labelled as such) |

Never train on `validation`/`test` days. New scenarios = new YAML entries (system overrides are deep-merged into `configs/system.yaml`).

## 9. Physical constraints guaranteed
* 0 ≤ charge, discharge ≤ 5 kW; never both in the same step.
* soc_min ≤ SOC ≤ soc_max at all times.
* import·export = 0 within a step; both 0 during outages.
* `pv_used + import + discharge = load_served + charge + export` (≤ 1e-9 kWh).
* All flows non-negative; flow attributions sum to their totals.

## 10. Integration tests Person 2 should keep green
* `python -m pytest -q` (Person 1 suite, 41 tests).
* Add in Person 2's suite: (a) env `reset`/`step` over one `base_train` episode with random actions, asserting every `flows["balance_residual_kwh"]` ≤ 1e-9; (b) the env never reads `oracle_*` keys unless a perfect-forecast flag is set; (c) no validation/test day appears in the training sampler.

## 11. Performance
Pure numpy/pandas; ≈ 7,700 steps/s on one CPU core including resets (all 305 training days, 7,321 steps, in under 1 s). No GPU or RL library is required by the simulator; check that `gymnasium` / `torch` are installable in your environment before choosing algorithms.
