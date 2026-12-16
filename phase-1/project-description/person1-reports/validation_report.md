# Physical and Data Validation Report (Person 1)

Reproduce: `python scripts/build_dataset.py && python scripts/run_validation.py && python -m pytest -q`
Machine-readable results: `reports/person1/validation_metrics.json`, per-day results: `validation_per_day.csv`.

## 1. Summary

| Check | Criterion | Result | Status |
|---|---|---|---|
| Energy balance, every step (all valid days, rule-based + 3,360 random-action steps) | \|residual\| ≤ 1e-9 kWh | max 8.9e-16 kWh | PASS |
| Multi-day storage conservation (PV + import = load + export + curtailment + losses + ΔE) | ≤ 1e-7 kWh | holds (test) | PASS |
| SOC bounds | soc_min ≤ SOC ≤ soc_max | [0.0, 1.0] observed | PASS |
| Power limits | ≤ 5 kW | never exceeded | PASS |
| Simultaneous charge & discharge | 0 hours | 0 hours | PASS |
| Simulated round-trip efficiency | = 0.90 | 0.900000 | PASS |
| Idle battery reproduces measured net grid exchange (504 days) | ≤ 0.003 kWh/h | max error 0.0 kWh | PASS |
| PV time alignment with the sun | PV in dark hours < 0.01 % | 0.5 kWh of 22,784 kWh (0.002 %) | PASS |
| Household PV vs national PV (independent source) | positive, strong | r = 0.873 hourly, 0.847 daily | PASS |
| Price data vs published statistics | ±1 % mean | 28.98 vs 28.98 (2016), 34.19 vs 34.2 (2017); negative hours 147 vs 146 | PASS |
| Carbon intensity vs UBA national factor | same order, explained gap | 453 / 424 g/kWh vs UBA 523 / 486 (−13 %) | PASS (explained) |
| Automated test suite | all pass | 51 passed | PASS |

## 2. Data validation

### 2.1 Time alignment (Figure 2)
Solar position for Konstanz was computed with the NOAA algorithm (`aem/validation/solar_geometry.py`). With the adopted interval-start convention, only 0.505 kWh of PV energy falls into hours when the sun is below the horizon for the whole hour (dawn/dusk rounding); the alternative convention would put 38.8 kWh there. The energy-weighted daily PV centre lies 21 min after astronomical solar noon — physically plausible for a slightly west-oriented roof and far from the ±60 min error a time-zone/DST mistake would produce. Household PV correlates with national PV (SMARD, an independent source) at r = 0.873 hourly.

![PV alignment](../../../reports/person1/figures/fig2_pv_alignment.png)

### 2.2 Market prices
Ember/ENTSO-E hourly prices: no missing hours 2015-01 … 2026-02; means 28.98 €/MWh (2016) and 34.19 €/MWh (2017) match the BNetzA (28.98) and Agora (34.2) figures; 97 and 147 negative-price hours (Agora: 146 for 2017 — Ember's gap interpolation can differ by one hour).

### 2.3 Generation mix and carbon intensity
SMARD 2017 lignite 129.3 TWh vs Fraunhofer ISE ≈ 134 TWh net public (−3.5 %). Generation-weighted direct CI: 453 g/kWh (2016), 424 g/kWh (2017). UBA's CO2 Strommix factor is 523 / 486 g/kWh. The 13 % gap is expected: UBA divides the CO2 of *all* German power generation (including industrial own generation, which is fossil-heavy) by the net electricity available for final consumption, whereas SMARD covers only public-grid feed-in, and our UBA fuel factors are per-fuel averages. Both series fall from 2016 to 2017 (UBA −7.1 %, ours −6.6 %). Sensitivity to the unspecified "other conventional" category: −1.7 … +6.7 % (2016), −0.3 … +2.1 % (2017).

The diurnal structure (Figure 5) shows why control matters: median price is lowest at night and at midday and peaks at 08:00 and 19:00; carbon intensity drops by ~110 g/kWh around midday as national PV displaces fossil generation.

![Grid signals](../../../reports/person1/figures/fig5_grid_signals.png)

### 2.4 Household data quality (Figure 3)
* 731 days in the study window; **504 valid** (305 train / 100 validation / 99 test).
* Exclusion reasons: 186 days with interpolated gaps > 3 h, 43 days copied from prior days by the provider, 17 days with negative derived load (a day can have several reasons).
* **Finding:** OPSD filled some gaps "with data of prior days" without setting its `interpolated` flag (e.g. the PV series repeats a single day from 2017-11-24 to year end; import/export repeat the profile from exactly 7 or 14 days earlier). A daily-total scatter against national PV first revealed this; a copy detector now removes all such days, and a test asserts none remain in the valid set.
* 2016 summer and autumn have fewer valid days than 2017; seasonal weekly-block splits keep ≥ 11 calendar months in every split.

![Day validity](../../../reports/person1/figures/fig3_day_splits.png)

### 2.5 Annual household figures (raw meters, full years)
| | 2016 | 2017 |
|---|---|---|
| PV generation | 11,074 kWh | 11,710 kWh (incl. copied Dec days) |
| Grid import / export (meters) | 3,920 / 8,698 kWh | 4,396 / 9,363 kWh |
| Derived demand (valid hours) | 6,299 kWh | 6,779 kWh |
| Peak hourly PV / demand | 8.5 / 8.8 kWh | 8.8 / 6.1 kWh |

## 3. Physical validation

### 3.1 Idle-battery reproduction of reality
With the battery disabled, the simulator must reproduce what the real house did. Over all 504 valid days the simulated **net** grid exchange equals the measured net exchange exactly (max error 0.0 kWh per hour). Gross import is 93.4 % of the metered gross import: in 4,164 hours the real house both imported and exported within the same hour (e.g. a cloud passing), which an hourly energy model nets. This is a known, quantified simplification (6.6 % of metered import).

### 3.2 Battery physics
Charging the empty battery at its feasible limit and discharging it fully returns exactly 90.0000 % of the AC input energy (datasheet RTE). Full charge at 5 kW takes 2.85 h. Unit tests cover efficiency, SOC limits under 500 random steps, rejection of infeasible or simultaneous charge/discharge, the battery's internal energy balance with self-discharge, and the warranty calibration of capacity fade (80 % after 37.8 MWh).

### 3.3 Plausibility with a simple self-consumption rule
A transparent rule (charge from PV surplus, discharge into deficit, no grid charging) was run over all 504 valid days in date order with SOC and capacity carried between consecutive days (52 restarts at SOC 0 after excluded gaps). Sensitivity to the restart SOC (audit_evidence.json): restarting at 0.5 or carrying SOC across the gap lowers the 504-day net cost by a further 69 € and 78 € respectively; the ranking of 'no battery' vs 'rule' is unchanged.

| KPI (504 valid days) | No battery | Self-consumption rule |
|---|---|---|
| Grid import | 5,308 kWh | 3,202 kWh |
| Grid export | 12,412 kWh | 9,575 kWh |
| Net energy cost (import − export revenue) | 73.08 € | −198.86 € |
| Import emissions | 2,511 kg CO2 | 1,546 kg CO2 |
| Self-consumption ratio = (PV→load + PV→battery) / PV | 21.3 % | 39.3 % |
| Autarky = 1 − grid→load / load | 38.8 % | 63.1 % |
| Battery cycles | – | 0.31 equivalent full cycles/day |
| Conversion losses | – | 260 kWh |
| Monetised degradation, default convention (0.464 €/kWh) | – | 977.93 € |
| Monetised degradation, capacity-value convention (0.093 €/kWh) | – | 195.58 € |
| Usable capacity at end | 13.5 kWh | 13.35 kWh |

The autarky gain (39 % → 63 %) is consistent with field data: the RWTH ISEA storage-monitoring programme reports a mean autarky of about 57 % for monitored German PV-battery homes. The energy-cost saving (272 € over 504 days) is smaller than the monetised degradation under the default convention (978 €) but larger than under the capacity-value convention (196 €). Which convention applies is an economic modelling choice, not a physics result (final audit, Issue A); Person 2 must state the one used and report sensitivity.

**Episode design finding.** If the same rule is run on *independent daily episodes that start empty*, the battery ends each day holding on average 7.4 kWh that is never used, and the net cost becomes +355.65 € — worse than having no battery. Daily RL episodes therefore need either SOC carried over, random initial SOC with a terminal value for stored energy, or multi-day episodes (`weekly_train` scenario). This is written into the interface contract.

![Simulated day](../../../reports/person1/figures/fig4_simulated_day.png)

### 3.4 Reliability under a synthetic outage (stress test, not observed data)
`outage_stress_test` removes the grid from 17:00 to 21:00 local time every test day. With the self-consumption rule: 266 kWh of load fell inside outage windows, 75.4 % of it was served from PV and battery, and 14 of 99 days had unmet load (65.4 kWh in total) — mostly winter days with little PV to charge the battery. No unmet load occurs outside outage hours, and import/export are exactly zero during outages (tests).

### 3.5 Edge cases covered by tests
Import limit binding (grid charging dropped before any load is shed); export disabled (surplus becomes forced curtailment); voluntary curtailment; battery export disabled; DST days of 23 and 25 hours; refusal of invalid days; deterministic reset; publication-time rule for known day-ahead prices.

![Example week](../../../reports/person1/figures/fig1_example_week.png)

## 4. Simplifications and their expected effect

| Simplification | Effect | Direction |
|---|---|---|
| Hourly netting of import/export | gross flows 6.6 % lower than metered | slightly understates import cost and export revenue equally |
| Constant power limit, no CC/CV taper | battery fills slightly faster near 100 % SOC | small optimism at high SOC |
| Linear throughput fade (warranty bound) | conservative ageing | overstates degradation cost |
| 2017 tariff components for both years | only spot varies | isolates the control signal |
| Average (not marginal) carbon intensity | standard attributional accounting | marginal effect of load shifting not captured |
| One household | results are site-specific | generalisation needs more households |

## 5. Unresolved limitations
* Installed PV capacity and orientation of residential4 are unknown (not needed by the model).
* Only 7 valid December days exist in the whole study period (4 train, 3 validation, 0 test) because of provider gap-filling; winter is represented mainly by January, February and November.
* SMARD's "other conventional" category definition changes at 2017-01-01; handled by proportional allocation.
* Spot-indexed retail tariffs were uncommon in 2016–17; the flat-tariff scenario covers the typical contract.
