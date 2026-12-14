# Technical Assumptions (Person 1)

Every quantity in the simulator is one of: **[M]** measured data, **[C]** calculated from measured data, **[S]** manufacturer specification, **[R]** law/regulator publication, **[A]** explicit engineering assumption. All parameters live in `configs/system.yaml`.

## 1. Time and alignment
| # | Item | Value | Type | Justification |
|---|---|---|---|---|
| T1 | Time step | 1 h | A | Resolution of prices (hourly day-ahead products in 2016–17) and of the processed household file. |
| T2 | Index convention | interval start, UTC | C | OPSD 60-min file: reading at t is the last reading in [t, t+1h) (`resample('60min').last()`), so `reading(t) − reading(t−1h)` = energy in [t, t+1h). Confirmed: only 0.5 kWh of 22,784 kWh PV falls into fully dark hours under this convention vs 38.8 kWh under the alternative. |
| T3 | SMARD local time | DST-aware localisation; repeated autumn hour assigned to CEST; missing second hour interpolated | C | The English SMARD export lists the autumn 02:00–03:00 hour once; 2 study hours affected (`ci_filled`). |
| T4 | Study period | 2016-01-01 – 2017-12-31 (local) | A | Two full years inside the household's coverage, within one bidding zone (DE-AT-LU). |

## 2. Data quality rules (no silent filling)
| # | Rule | Effect |
|---|---|---|
| Q1 | OPSD interpolation flags are kept (`pv_interpolated`, `meter_interpolated`). | 100 PV hours, 2,715 meter hours flagged. |
| Q2 | A day is invalid if any run of consecutive interpolated hours exceeds **3 h**. | Linear interpolation of cumulative meters conserves energy but erases the profile over longer gaps. 186 days excluded. |
| Q3 | A day is invalid if its PV, import or export profile repeats an earlier day (≤ 28 days back) within 0.003 kWh at every hour. | OPSD fills some gaps "with data of prior days" without flagging them. 43 days excluded (incl. 2017-11-24 … 2017-12-31 PV). |
| Q4 | Derived load < −0.003 kWh → NaN, day invalid; −0.003 ≤ load < 0 → 0. | 0.003 kWh = 3 meters × 0.001 kWh reading resolution. 35 h NaN, 1 h zeroed. |
| Q5 | Simulator refuses any episode touching an invalid day. | Guarantees only real, quality-checked hours are simulated. |
Result: 504 of 731 days valid.

## 3. PV generation
| # | Item | Value | Type | Justification / limitation |
|---|---|---|---|---|
| P1 | Generation model | measured AC output × `pv.scale` | M | Already embeds irradiance, temperature, orientation, soiling, inverter losses. No irradiance model needed and no forecasting introduced. |
| P2 | `pv.scale` | 1.0 | A | Real system. Scenarios use 0.5 / 1.5 for sizing sensitivity. |
| P3 | Installed kWp, orientation | not published by OPSD | – | Not required. Peak hourly energy 8.8 kWh; energy-weighted daily centre 21 min after solar noon (slightly west-facing array plausible). |
| P4 | Site coordinates | 47.66 N, 9.18 E | A | Konstanz centre; only used for the solar-geometry validation. |

## 4. Demand
| # | Item | Value | Type | Justification |
|---|---|---|---|---|
| D1 | Load = PV + import − export | – | C | Energy balance at the meter; residential4 had no battery. Includes heat pump and EV charging. |
| D2 | Demand is inflexible | – | A | Project scope is storage/grid allocation; load shifting would require appliance-level control data. |
| D3 | `demand.scale` | 1.0 | A | Real household. `load_high_test` uses 1.3. |

## 5. Battery (Tesla Powerwall 2 AC)
| # | Item | Value | Type | Source / justification |
|---|---|---|---|---|
| B1 | Usable capacity | 13.5 kWh | S | Datasheet "usable energy", 100 % depth of discharge. Sized ≈ 1 kWh per kWp-class system and ~0.75 × mean daily demand (17–18 kWh/day). |
| B2 | Max continuous charge / discharge | 5 kW / 5 kW | S | Datasheet (DE: limited to 5 kW for grid-code compliance). Full charge ≈ 2.85 h. |
| B3 | Round-trip efficiency | 90 % (AC-AC) | S | Datasheet, 25 °C, 3.3 kW, beginning of life. |
| B4 | One-way efficiencies | η_c = η_d = √0.9 = 0.9487 | A | Symmetric split of the RTE; standard when only RTE is published. |
| B5 | SOC limits | 0–1 of usable capacity | S | 100 % DoD on usable energy. `battery_reserve_test` uses soc_min 0.2. |
| B6 | Self-discharge | 0 %/h (configurable) | A | Not given in datasheet; standby consumption ignored. If enabled, it never takes energy below soc_min (BMS reserve). |
| B7 | No simultaneous charge/discharge | enforced | A | Single AC inverter; one signed set-point. |
| B8 | Power independent of SOC | constant 5 kW limit until SOC bound | A | No CC/CV taper modelled; acceptable at hourly resolution. |
| B9 | Degradation | linear in AC discharge throughput: C ← C − 7.14·10⁻⁵ kWh per kWh discharged (= 80 % after 37.8 MWh ≈ 2,800 equivalent full cycles) | S → A | Tesla Powerwall warranty, EMEA Rev. 1.16 (effective 3 Dec 2025 — **not** the 2017 warranty text): Germany ≥ 80 % at 10 years; *unlimited cycles* for self-consumption / time-based control / backup; a 37.8 MWh limit, measured at the battery AC output, applies only to other applications. Using 37.8 MWh as the throughput at which the battery reaches 80 % is therefore an **assumption** (a warranty bound, not a measured cycle life). Only discharge (AC output) throughput causes fade, consistent with the warranty metric. Calendar ageing (time-driven, independent of control) and temperature are not modelled: they shift total ageing but not the marginal effect of a dispatch decision; over 10 years the rule-based case would cycle only ≈ 15 MWh, so calendar ageing would dominate real ageing. |
| B10 | Monetised degradation | default `replacement_over_lifetime_throughput`: 1,300 €/kWh × 13.5 kWh / 37,800 kWh = **0.464 €/kWh discharged**; alternative `capacity_loss_value`: 1,300 €/kWh × 7.14·10⁻⁵ = **0.093 €/kWh** | A (price: secondary source) | Two legitimate conventions (final audit, Issue A): the default assumes the battery is retired at 80 % and spreads the full replacement cost over the throughput to that point (cycle-ageing-cost convention, upper bound); the alternative values only the capacity actually lost at the new-battery price (lower bound). They differ by exactly the factor (1 − 0.8). Price: RWTH ISEA Speichermonitoring 2018 (end-2017 mean ≈ 1,300 €/kWh incl. power electronics and VAT), cited via pv-magazine and solarserver reports, not from the primary PDF. Reported separately (`degradation_cost_eur`), **never** included in `net_energy_cost_eur`, so no double counting. |
| B11 | Grid charging | allowed (switchable per step) | A | Lets the controller exploit dynamic prices; EEG/self-consumption rules on mixed storage are not modelled. |
| B12 | Battery export | not allowed | A | EEG feed-in tariff remunerates PV energy only; battery energy serves local load. |

## 6. Grid connection
| # | Item | Value | Type | Justification |
|---|---|---|---|---|
| G1 | Import/export limit | 43.5 kW | A | 3 × 63 A × 230 V house connection; never binding (peak load 8.8 kWh/h). Tests force a small limit to verify behaviour. |
| G2 | Hourly netting | import and export cannot both be non-zero in one step | A | Inherent to an hourly energy model. On valid days the real meters show both in 2,788 hours (4,164 over all days); netting hides 375.6 kWh = **6.6 %** of metered import. Billing that hidden energy at import price minus FiT would add 65.87 € (504 days) to the idle-case bill; hidden import emissions 162 kg. Net exchange is reproduced exactly. |
| G3 | Outages | none in real data; synthetic 17:00–21:00 daily outage only in `outage_stress_test` | A | Germany's SAIDI is ~12 min/yr; reliability is therefore studied as a labelled stress test. During outages the inverter serves load from PV/battery automatically (`outage_auto_backup`). |
| G4 | Reliability metric | `unmet_load_kwh` | C | Only non-zero during outages or if a limit binds. |

## 7. Tariff (2017 German household, dynamic retail product)
Import price: `p_import(t) = (spot(t)/1000 + Σ components) × (1 + VAT)` [€/kWh].

| Component (net, ct/kWh) | Value | Type | Source |
|---|---|---|---|
| Network charge incl. metering | 7.30 | R | BNetzA/BKartA Monitoringbericht 2017, household average at 1 Apr 2017 |
| Concession fee | 1.59 | R | KAV §2(2)1b, municipalities up to 100,000 inhabitants (Konstanz: 77,796 at the 2011 census, 86,437 at the 2022 census) |
| EEG surcharge | 6.880 | R | Federal Government / TSOs, 2017 |
| KWKG surcharge | 0.438 | R | netztransparenz.de / KWKG annual statement 2017 |
| §19 StromNEV surcharge | 0.388 | R | 2017 value |
| Offshore liability surcharge | −0.028 | R | 2017 value |
| Interruptible-loads (AbLaV) surcharge | 0.006 | R | 2017 value |
| Electricity tax | 2.05 | R | StromStG |
| Supplier margin (sales, procurement premium) | 3.049 | C | Residual so that the tariff equals the BNetzA 2017 average (29.86 ct/kWh incl. VAT) at the 2017 mean spot price: 29.86/1.19 − (7.30+1.59+6.88+0.438+0.388−0.028+0.006+2.05) − 3.419 |
| VAT | 19 % | R | UStG |

Resulting import price on valid hours: 15.9 – 45.3 ct/kWh, mean 29.6 ct/kWh.
* **T-1** 2017 components are applied to 2016 as well, so that only the wholesale price varies across the study period (isolates the control signal). Quantified (audit): 2016 levies and taxes were 0.467 ct/kWh (net) lower, so 2016 import prices are overstated by 0.556 ct/kWh gross ≈ 1.9 % of the mean 2016 import price — a level shift that does not change the hourly price shape. 2016 network charges were not re-sourced.
* **T-2** Dynamic (spot-indexed) household tariffs existed but were rare in 2016–17; the flat-tariff scenario (`flat_tariff_test`, 29.86 ct/kWh) represents the typical contract.
* **Export**: EEG 2017 fixed feed-in tariff for rooftop PV ≤ 10 kWp commissioned January–April 2017: **12.30 ct/kWh** [R]. The real system may exceed 10 kWp (blended rate would be marginally lower); `spot_export_test` remunerates export at the spot price instead.

## 8. Carbon intensity
`CI(t) = Σ_f G_f(t)·EF_f / (Σ_all G(t) − G_other_conv(t))`

| Item | Value | Type | Source / justification |
|---|---|---|---|
| EF lignite / hard coal / gas | 1,142 / 815 / 374 g CO2/kWh_el | R | UBA Climate Change 10/2019, Table 2 (2017, direct CO2 per kWh of electricity) |
| Non-fossil sources | 0 g/kWh (direct) | A | Direct (operational) accounting, consistent with UBA's CO2 Strommix factor. Life-cycle emissions excluded. |
| "Other conventional" | proportional allocation | A | No UBA factor; SMARD redefined the category on 2017-01-01 (≈ 47 → 12 TWh/yr). Sensitivity: assigning gas/hard-coal factors changes the annual mean by −1.7 to +6.7 % (2016) and −0.3 to +2.1 % (2017). |
| Accounting scope | emissions attributed to imports only (`import_emissions_kg`); exports reported separately (`export_displaced_emissions_kg`), not credited | A | Avoids double counting of PV already credited to the grid mix. |
| Average vs marginal | average (attributional) intensity | A | Marginal emission factors would require a dispatch model of the German system; out of scope. |

## 9. Scope guards
* Solar PV is the only local generation. National wind output enters only the CI denominator.
* No forecasting model is built. Agents observe (a) day-ahead prices as published by the auction schedule and (b) past realised values. Current-hour actuals are ground truth, available through `sim.ground_truth()` and placed in observations only when a simulator is created with `expose_oracle=True` (a declared perfect-forecast experiment).
