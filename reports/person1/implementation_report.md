# Implementation Report (Person 1 — Real-World Data and Energy-System Modelling)

## 1. Objective
Provide a validated, real-data simulator of a residential PV–battery–grid–demand system on which Person 2 can build multi-agent RL controllers that trade off operating cost, CO2 emissions, reliability, renewable utilisation and battery wear.

## 2. Architecture

```
data/raw  ──► src/aem/data/loaders.py ──► src/aem/data/preprocess.py ──► data/processed/
 (OPSD, Ember, SMARD)   hourly UTC frames     quality mask, CI, splits      aem_hourly_dataset.csv
                                                                             day_index.csv
configs/system.yaml ──► src/aem/config.py (typed, validated parameters)
configs/scenarios.yaml ► src/aem/scenarios.py (days, overrides, stress tests)
                                │
src/aem/models/  pv.py · demand.py · battery.py · grid.py (+ data/tariff.py, data/carbon.py)
                                │
src/aem/simulator.py  EnergySystemSimulator.reset()/step()/observe()  ──►  Person 2
src/aem/reference_dispatch.py  (idle + self-consumption rules, validation only)
src/aem/validation/solar_geometry.py
scripts/  acquire_data.sh · extract_smard_subset.py · build_dataset.py · run_validation.py
tests/    test_battery.py · test_simulator.py · test_data.py   (51 tests)
```

Dependencies: Python ≥ 3.10, numpy, pandas, pyyaml (simulator); matplotlib (figures); pytest. No RL library is imported by Person 1 code.

## 3. Data pipeline
1. **Acquisition** (`scripts/acquire_data.sh`): git checkout of two pinned public repositories that host the original files; SHA-256 verification (`data/raw/SHA256SUMS`). Verification against the original publishers is documented in the dataset selection report.
2. **Loaders** (`aem/data/loaders.py`):
   * OPSD cumulative meters → hourly energy by differencing; OPSD's `" | "`-separated interpolation markers mapped to per-interval flags (an interval is interpolated if either bounding reading was).
   * Ember prices → UTC series; checked monotonic and duplicate-free.
   * SMARD 15-min local-time export → DST-aware UTC, quarter-hours summed to hours; the missing repeated autumn hour interpolated and flagged.
3. **Preprocessing** (`aem/data/preprocess.py`): study window, derived load, negative-load handling, carbon intensity (`aem/data/carbon.py`), copied-day detection, day validity (≤ 3 h interpolation runs, no copies, no negative load, complete), two split schemes, build metadata with input hashes. Runtime ≈ 3 s.

## 4. Physical models
| Model | File | Equations / behaviour |
|---|---|---|
| PV | `models/pv.py` | `P_pv(t) = scale · E_measured(t)` (AC). |
| Demand | `models/demand.py` | `L(t) = scale · (E_pv + E_imp − E_exp)(t)`; inflexible. |
| Battery | `models/battery.py` | `E⁺ = E·(1−s) + η_c·P_c·Δt − P_d·Δt/η_d`; `η_c = η_d = √RTE`; `C·soc_min ≤ E ≤ C·soc_max`; power ≤ rating; P_c·P_d = 0; `C⁺ = C − k·P_d·Δt`, `k = (1−0.8)·13.5/37,800`. Feasible-power functions `max_charge_kw()` / `max_discharge_kw()`. Loss defined so the battery's own balance closes exactly. |
| Grid | `models/grid.py` | Import/export prices from tariff module, hourly CI, connection limits, availability mask. |
| Tariff | `data/tariff.py` | dynamic: `(spot + Σ components)·(1+VAT)`; flat; export: EEG FiT or spot. |
| Carbon | `data/carbon.py` | `CI = Σ G_f·EF_f / (Σ G − G_other)` (proportional allocation of "other conventional"). |

## 5. Simulator
`EnergySystemSimulator` (`simulator.py`) holds one episode window. `step(ControlAction)` performs the deterministic dispatch documented in the interface contract (clip → balance → limits → battery update → accounting), asserts the energy balance, appends a full flow record to `history`, and returns the next observation. Observations separate information that is known in advance (calendar, SOC, day-ahead prices), realised in the past (previous-hour PV/load/CI) and *oracle* current-hour values. `known_prices_ahead()` respects the day-ahead publication time. `Scenario` objects (`scenarios.py`) bind day lists, system overrides, aged-battery initial capacity, synthetic outage masks and price transformations to a simulator.

## 6. Testing (51 tests after the final audit, `python -m pytest -q`, ≈ 2–3 s)
* **Battery units (16):** efficiencies, charge/discharge arithmetic, round-trip = 90 %, rejection of simultaneous/infeasible operation, SOC bounds under random operation, internal energy balance with self-discharge, warranty calibration, parameter validation; audit additions: the two degradation-cost conventions, fade only from discharge throughput.
* **Simulator integration (25):** random actions on real days satisfy every invariant (balance, non-negativity, power and SOC limits, no simultaneous charge/discharge or import/export, attribution sums, SOC continuity, cost/emission consistency); multi-day storage conservation; idle reproduces measured net exchange; self-consumption never increases import; grid-charging, battery-export, export and curtailment switches; outage behaviour; import-limit load shedding order; refusal of invalid days; DST day lengths; terminal behaviour; action validation; day-ahead publication rule; determinism; audit additions: default observation contains no oracle keys, oracle only when declared, previous-hour values strictly past and from valid data only, no scenario yields an excluded day, contiguous-block helper.
* **Data (10):** raw checksums; processed coverage and monotonic UTC index; valid hours complete and physical; PV aligned with the sun; disjoint, seasonal splits; no copied days in the valid set; CI formula; tariff reproduces the regulator's 2017 average; build metadata hashes match.

## 7. Results
See `validation_report.md`. Key figures: energy-balance residual ≤ 8.9e-16 kWh; simulated RTE 0.9000; idle battery reproduces metered net exchange exactly; self-consumption rule raises autarky from 38.8 % to 63.1 % on 504 valid days (field reference ≈ 57 %).

## 8. Deviations from the original plan and why
* **Data mirrors instead of direct downloads** — publisher hosts blocked from the build environment; mitigated by pinned commits, checksums and verification against publishers.
* **Copied-day detector added** — discovered during validation that the provider's gap filling is not always flagged; 43 days removed.
* **Seasonal block split as default** — after quality filtering, 2016 summer has few valid days; a pure year split would train on a winter-heavy year. The chronological split remains available.
* **Irradiance data not used** — measured PV output makes an irradiance model unnecessary; time alignment is instead validated with computed solar geometry and the national PV series.

## 9. Remaining work for later stages
Person 2: environment, MDP, agents, algorithms (see interface contract, especially the episode/terminal-SOC requirement and degradation weighting). Person 3: baselines, evaluation and XAI using the KPI quantities and stress scenarios provided.
