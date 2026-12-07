# Person 1 — Completion and Handover Report

**Date:** 2026-12-07 · **Stage:** 1 of 3 complete · **Next:** waiting for the instruction "Proceed with Person 2."

## 1. End-of-stage checks (all executed)
| Check | Result |
|---|---|
| Full test suite | `python -m pytest -q` → **50 passed** (41 at handover + 9 regression tests added by the final audit) |
| Simulator works | all 504 valid days simulated; ≈ 7,700 steps/s |
| Energy balance & constraints | max residual 8.9e-16 kWh; SOC ∈ [0, 1]; ≤ 5 kW; 0 simultaneous charge/discharge hours |
| Data present & documented | `data/raw` (5 files, SHA-256 verified, `SOURCES.md`), `data/processed` (3 files) |
| Reproducibility | fresh copy: `acquire_data.sh` re-downloads and verifies all raw files; `build_dataset.py` reproduces the processed CSVs byte-for-byte; tests pass |

## 2. Task checklist (project brief §3, Person 1)
| # | Task | Status | Evidence |
|---|---|---|---|
| 1 | Research, acquire, validate real datasets | Done | dataset_selection_report §3–5 |
| 2 | Select non-wind renewable source | Done — rooftop solar PV (measured) | dataset_selection_report §4 |
| 3 | Acquisition & preprocessing pipeline | Done | `scripts/acquire_data.sh`, `src/aem/data/*`, `scripts/build_dataset.py` |
| 4 | Renewable generation model | Done | `models/pv.py` |
| 5 | Battery model | Done | `models/battery.py` |
| 6 | State of charge | Done | `Battery.soc`, tests |
| 7 | Charge/discharge constraints | Done | `max_charge_kw/max_discharge_kw`, simulator clipping, tests |
| 8 | Charge/discharge efficiency | Done | √0.9 each way; simulated RTE 0.9000 |
| 9 | Capacity, power limits, operating bounds | Done | `configs/system.yaml` (datasheet) |
| 10 | Cycling & degradation | Done — warranty-calibrated throughput fade + EFC counter | technical_assumptions B9–B10 |
| 11 | Demand model from real data | Done | `models/demand.py` (meter balance) |
| 12 | Grid interaction incl. export | Done — import/export, limits, outages, switches | `models/grid.py`, `simulator.py` |
| 13 | Prices & carbon emissions | Done — dynamic/flat tariff, EEG/spot export, hourly CI | `data/tariff.py`, `data/carbon.py` |
| 14 | Integrated simulator | Done | `simulator.py`, `scenarios.py` |
| 15 | Validate energy balance & physics | Done | validation_report |
| 16 | Automated tests | Done — 50 tests | `tests/` |
| 17 | Document assumptions, sources, models, limitations | Done | six reports in `reports/person1/` |
| 18 | Interface contract for Person 2 | Done | person2_interface_contract.md |

Not implemented (by design, belongs to Persons 2/3): RL environment, agents, algorithms, XAI, evaluation baselines. The two rules in `reference_dispatch.py` exist only to validate physics.

## 3. Deliverables
`data/raw/*` (originals + SOURCES.md + SHA256SUMS) · `data/processed/*` · `reports/person1/data_dictionary.md` · `dataset_selection_report.md` · `implementation_report.md` · `technical_assumptions.md` · `validation_report.md` (+ `validation_metrics.json`, `validation_per_day.csv`, 5 figures) · `person2_interface_contract.md` · source code in `src/aem/` · tests in `tests/` · Stage 0 plan in `docs/00_project_plan.md`.

## 4. Key facts for Person 2
* 504 valid days: train 305 / validation 100 / test 99 (seasonal weekly blocks), or chronological 182 / 75 / 247.
* Hourly steps; whole local days per episode (23/24/25 h).
* Controls: battery set-point (kW), PV curtailment fraction, grid-charging switch, export switch.
* Reward quantities per step: net energy cost (€), import emissions (kg), unmet load (kWh), PV use/curtailment, grid import, battery throughput, fade and monetised degradation (€).
* **Two design decisions Person 2 must make explicitly:** (1) how energy left in the battery at episode end is valued (daily episodes starting empty make storage look harmful); (2) how strongly to weight degradation (0.464 €/kWh discharged at 2017 prices exceeds the ~0.17 €/kWh self-consumption spread).

## 5. Unresolved limitations
1. Original publisher hosts were unreachable from the build environment; files come from pinned GitHub copies verified by spot-checks and published statistics, not from a direct download of the publisher URL.
2. One household; PV kWp/orientation unknown.
3. Hourly netting hides 6.6 % of gross metered import (net exchange exact).
4. Only 7 valid December days (provider gap-filling); none in the test split.
5. Carbon intensity covers public-grid generation only, direct CO2, average not marginal; ~13 % below UBA's national factor.
6. 2017 tariff components applied to 2016; dynamic retail tariffs were rare in 2016–17 (flat-tariff scenario provided).
7. Battery: no temperature, CC/CV taper or calendar ageing; degradation is warranty-bound (conservative).
8. Outages are synthetic stress tests, clearly labelled.
9. The build environment lacks network access for `pip`; `gymnasium`/`torch` were not available there. Person 2 must confirm RL library availability in the environment where training will run.

**Stage 1 is complete. Stopping here until "Proceed with Person 2."**
