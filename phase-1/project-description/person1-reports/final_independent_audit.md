# Person 1 — Final Independent Audit and Person 2 Readiness Gate

**Audited:** `github.com/mohamedkhaled5543/adaptive-energy-management` at commit `e09dd01` (reviewed 2026-12-07).
**Environment:** Linux, Python 3.13, numpy 2.5.3, pandas 3.0.5, pyyaml 6.0.3, pytest 9.1.1.
**Evidence:** every number below is produced by `python scripts/audit_checks.py` (→ `reports/person1/audit_evidence.json`) or `python scripts/run_validation.py` (→ `validation_metrics.json`), unless a published source is cited.
**Status of changes:** the implementation and audit changes described below were committed and pushed in `e09dd01`; this audit report is included in that commit.

---

## A. Executive decision

# APPROVED FOR PERSON 2 WITH DOCUMENTED LIMITATIONS

Two genuine defects were found and fixed: (1) **oracle leakage risk**: current-hour actuals sat in the same observation dict as legitimate inputs; (2) **cross-platform reproducibility**: Windows-built metadata broke a test on Linux, and nothing protected the checksummed data from line-ending conversion. Provenance wording was corrected where it overstated the verification level. The degradation model is kept, with its economic interpretation made explicit and a second convention added for sensitivity analysis. No physics, data selection or split was changed; the processed dataset is byte-identical before and after the audit.

---

## B. Decision table

| # | Issue | Evidence | Severity | Must fix before P2? | Decision | Action taken |
|---|---|---|---|---|---|---|
| A1 | Degradation €/kWh convention (full replacement over lifetime vs value of lost capacity) | 0.464 vs 0.093 €/kWh; ratio = 1 − 0.8 exactly | MEDIUM | No | KEEP WITH LIMITATIONS | Added `degradation_cost_method` option (default unchanged), tests, sensitivity in reports |
| A2 | Meaning of 37.8 MWh | Warranty EMEA Rev 1.16 (2025): DE self-consumption/time-based = unlimited cycles; 37.8 MWh (AC output) only for other applications | MEDIUM | No | DOCUMENT ONLY | technical_assumptions B9 rewritten: lifetime throughput is an assumption, not a measured cycle life |
| A3 | €1,300/kWh source | Secondary (pv-magazine, solarserver reporting RWTH ISEA 2018) | LOW | No | DOCUMENT ONLY | Labelled as secondary source |
| A4 | Double counting / wrong application | `degradation_cost_eur` never enters `net_energy_cost_eur`; fade only on AC discharge | – | No | KEEP AS IS | Regression test: charging alone causes no fade |
| A5 | Reported capacity / cost after evaluation | expected 13.34955 kWh vs reported 13.3495; 2,106.3 kWh × 0.4643 = 977.93 € = reported | – | No | KEEP AS IS | – |
| B1 | Oracle values in default observation | `observe()` returned `oracle_*` alongside SOC/prices | **HIGH** | **Yes** | **FIX NOW** | Observation boundary (`OBSERVATION_KEYS`), `ground_truth()`, `expose_oracle=False` default, 3 tests |
| B2 | `*_prev_*` = NaN at every reset | t = 0 always NaN | LOW | No | FIX NOW (small) | t = 0 uses the previous hour if it is valid data, else NaN; test |
| B3 | `sim.data` exposes the whole episode window | public attribute | LOW | No | DOCUMENT ONLY | Contract lists it as evaluation-only |
| C1 | Single household | 1 of 6 CoSSMic residences | MEDIUM | No | DEFER TO FUTURE WORK | Disclosed; residential3/6 (same file, PV+meters) are the natural extension |
| C2 | PV kWp / orientation unknown | not in OPSD metadata | LOW | No | KEEP AS IS | Not needed by a measured-output model; nothing invented |
| C3 | Hourly netting | 375.6 kWh = 6.6 % of metered import hidden; ≈ 65.87 € bill effect; 162 kg CO2 | MEDIUM | No | DOCUMENT ONLY | Quantified in technical_assumptions G2 |
| C4 | December coverage | valid Dec days: 4 train, 3 validation, **0 test**; Nov test = 1 | MEDIUM | No | DEFER TO PERSON 2/3 | Disclose; report per-season metrics |
| C5 | 2017 tariff applied to 2016 | 2016 prices overstated by 0.556 ct/kWh gross = 1.9 % (levy level shift) | LOW | No | DOCUMENT ONLY | Quantified in T-1 |
| C6 | Carbon intensity scope | direct CO2, public-grid generation, average (not marginal, not lifecycle, no imports) | MEDIUM | No | DOCUMENT ONLY | Already documented; restated in handover |
| C7 | Exclusion rules discard data? | copy detector: flagged ≤ 0.001 kWh vs closest genuine day 0.019–0.103 kWh; 3 h threshold → 504 days (2 h: 455, 4 h: 543, 6 h: 614) | LOW | No | KEEP AS IS | Rules justified; sensitivity recorded |
| D1 | 536 vs 504 valid days | 32 days excluded **only** for being provider copies; 504 + 32 = 536 | – | No | KEEP AS IS | Explained (§C-D below) |
| D2 | Leakage between splits | block split: 12 test / 13 validation days have a train neighbour (±1 day); chronological split: train ≤ 2016-12-26, eval ≥ 2017-01-01 | MEDIUM | No | DEFER TO PERSON 2/3 | Use chronological split for generalisation claims |
| D3 | Windows paths in `build_metadata.json` | `test_build_metadata_records_inputs` **failed on Linux** on the pushed repo | MEDIUM | Yes | **FIX NOW** | POSIX paths in builder; regression assertion |
| D4 | Line endings of data files on Windows | no `.gitattributes`; writers used `os.linesep` (CRLF on Windows) | MEDIUM | Yes | **FIX NOW** | `.gitattributes`: raw data `-text` (byte-exact), generated CSV/JSON `text eol=lf`; all writers emit LF explicitly; regression test |
| D5 | Deterministic rebuild | two builds identical; processed CSV SHA-256 `e3d4e6c7…` unchanged by audit | – | No | KEEP AS IS | – |
| E1 | Energy balance & constraints | residual ≤ 8.9e-16 kWh (3,360 random + 504-day runs), SOC [0, 1], 0 simultaneous charge/discharge, RTE 0.900000 | – | No | KEEP AS IS | – |
| E2 | KPI definitions | self-consumption used `1 − export/PV`, autarky `1 − import/load` (wrong under curtailment/grid charging) | LOW | No | FIX NOW | Now from flow attribution; numbers unchanged (curtailment 0 in those runs) |
| E3 | Gap-reset SOC | restart SOC 0 / 0.5 / carry: −199.04 / −268.26 / −277.01 € (504 days) | MEDIUM | No | DOCUMENT ONLY + helper | `Scenario.contiguous_blocks()`; protocol in contract |
| F1 | Provenance claims stronger than evidence | OPSD "character-for-character" was a model-mediated sample-prefix check | MEDIUM | Yes (honesty) | **FIX NOW** (docs) | Verification levels L1–L4 stated per file |
| G1 | Interface gaps (oracle boundary, seeding, NaN, eval protocol) | contract lacked them | MEDIUM | Yes | **FIX NOW** (docs + tests) | Contract §3, §6, §7, §10 updated |

Wind scope check: the only source lines mentioning wind are `data/carbon.py:8` (docstring) and `data/loaders.py:26-27` (SMARD column rename); no processed column carries wind data; wind enters only the national generation total used as the carbon-intensity denominator. **No wind generation exists or was introduced.**

---

## C. Issue-by-issue findings

### Issue A — Battery degradation cost
**Investigated:** `src/aem/config.py` (`BatteryParams`), `src/aem/models/battery.py` (`step`), `src/aem/simulator.py` (flows), `configs/system.yaml`, the Tesla warranty, the price source, validation outputs.

**Implementation.** Fade per kWh of AC discharge `k = (1 − 0.8)·13.5/37,800 = 7.143e-5 kWh/kWh`, applied once per step to `discharge_kwh`. Monetised wear `degradation_cost_eur = discharge_kwh × 1,300 × 13.5 / 37,800 = 0.4643 €/kWh`. It is reported in its own flow and is **never** added to `net_energy_cost_eur`, so there is no double counting.

**Warranty (re-checked).** Tesla Powerwall warranty EMEA **Rev. 1.16, effective 3 Dec 2025**. Germany is in the 80 %-at-10-years group; for solar self-consumption, time-based control and backup there are *unlimited cycles*; the 37.8 MWh limit applies to "any other application" and is measured at the battery **AC output**. Consequences:
* AC vs DC: the model's use of AC discharge throughput matches the warranty metric. ✔
* 37.8 MWh is **not** a cycle-life measurement and is **not** the binding warranty term for this household's use; equating "80 % after 37.8 MWh" is an assumption. The 2017 warranty text was not available; Rev. 1.16 may differ from it.
* Timescale: the rule-based case cycles 0.31 full cycles/day ≈ 113/yr ≈ 15.3 MWh in 10 years, so real end of life would be calendar-driven. Calendar ageing does not depend on dispatch, so omitting it does not bias control decisions; it would bias total lifetime cost figures.

**Economic interpretation.** Two conventions, both used in the literature, are **not** interchangeable:
* *Replacement over lifetime throughput* (default): the unit is retired at 80 %, so every kWh discharged consumes 1/37,800 of the full replacement value → 0.464 €/kWh. An upper bound under these parameters.
* *Capacity-loss value*: only lost capacity is valued at the new-battery price (no retirement threshold) → 0.093 €/kWh, a lower bound.
They differ by exactly the factor 0.2. For the 504-day self-consumption run: 977.93 € vs 195.58 €, against an energy-cost saving of 271.94 €. The 2017 mean self-consumption spread (import price − FiT) is 0.176 €/kWh, i.e. between the two conventions. **The choice therefore flips the economic sign of storage** and must be explicit.

**Price.** 1,300 €/kWh is the RWTH ISEA Speichermonitoring 2018 end-2017 mean system price incl. power electronics and VAT, as reported by pv-magazine/solarserver (secondary; the primary PDF was not retrieved).

**Decision: KEEP WITH LIMITATIONS.** The formula is internally correct and a standard convention; replacing it because another gives a smaller cost would be arbitrary. Code change: a backward-compatible option `battery.degradation_cost_method` (`replacement_over_lifetime_throughput` default | `capacity_loss_value`) so Person 2 can run the required sensitivity, plus tests. **Remaining limitation:** lifetime throughput and price are assumptions; no calendar or temperature ageing.

### Issue B — Oracle observations
**Investigated:** all occurrences of `oracle_` (`simulator.py:158-160`, `reference_dispatch.py:19`, contract).
**Finding.** `observe()` placed `oracle_pv_kwh`, `oracle_load_kwh` and `oracle_carbon_intensity_kg_per_kwh` (actuals of the hour being decided) in the **same dict** as SOC and prices. They are not future beyond the current hour, but for an hourly decision they are a perfect forecast. An environment that flattens `observe()` into a state vector — the obvious implementation — would leak them silently. That is a genuine risk to training and evaluation validity, not just a documentation issue.
Classification: current known = SOC, limits, calendar, current day-ahead price; published future = `known_prices_ahead`; past = `*_prev_*`; perfect forecast = current-hour actuals; evaluation-only ground truth = `sim.data`, model arrays, `history`.
**Decision: FIX NOW (backward-compatible).** `OBSERVATION_KEYS` defines the approved set; oracle keys are excluded by default and returned by `sim.ground_truth()`; `EnergySystemSimulator(..., expose_oracle=True)` / `make_simulator(expose_oracle=True)` restores them for a declared perfect-forecast experiment. Nothing was deleted. The validation rule (`reference_dispatch.self_consumption_policy`) now reads `ground_truth()`: it emulates a local inverter that measures the bus in real time, which is physically realisable but is not an hourly-agent information set. Also fixed: at t = 0, `*_prev_*` comes from the previous hour when it is valid data (it was always NaN). Tests: default keys = `OBSERVATION_KEYS`; oracle only when declared and equal to realised flows; `*_prev_*` strictly past; t = 0 rule for valid/invalid previous day. **Remaining:** `sim.data` is still reachable by code — documented as evaluation-only.

### Issue C — Dataset quality
| Concern | Verified against records | Impact | Bias | Classification |
|---|---|---|---|---|
| Single household | `DE_KN_residential4` only | Results are site-specific | External validity only | Requires future research (residential3/6 available in the same raw file) |
| PV metadata | OPSD gives none | None on simulation (measured AC output) | – | Acceptable limitation |
| Hourly netting | 2,788 of 12,097 valid hours have both flows; 375.6 kWh (6.6 %) hidden | ≈ 65.87 € and 162 kg CO2 over 504 days in the no-battery case | Lowers the absolute cost of all controllers; a battery would absorb part of the intra-hour mismatch in reality, so absolute savings are slightly understated | Should be disclosed; Person 2 can proceed |
| December | valid Dec days 4/3/0 (train/val/test); Nov test 1 | Test set has no December | Winter-night behaviour under-tested | Person 2/3 report per-season metrics and disclose |
| 2016 tariff | 2016 levies 9.267 vs 2017 9.734 ct net | +0.556 ct/kWh gross (1.9 %) on 2016 import prices | Uniform level shift; price shape unchanged | Acceptable, documented |
| CI scope | formula in `data/carbon.py`; 2016/2017 CI 453/424 vs UBA 523/486 g/kWh | ≈ 13 % below UBA national factor; average, not marginal | Emission *reductions* from load shifting are attributional estimates | Acceptable, must be disclosed |
| Exclusions | 186 interpolated-gap, 43 copied, 17 negative/missing-load days (overlapping) | 227 excluded | Rules are evidence-based (copy detector separates cleanly: ≤ 0.001 kWh vs ≥ 0.019 kWh); relaxing to 6 h would add 110 days of interpolated profiles | Keep; no valid data discarded without a recorded reason |

### Issue D — Split and reproducibility
* **536 vs 504.** The 536-day build preceded the copied-day rule. The provider filled some gaps with copies of earlier days without flagging them (e.g. PV 2017-11-24 … 12-31 repeats one day; import/export repeat the profile from 7 or 14 days before). A copied PV day combined with real meter readings gives a wrong derived load. 43 days are copies; **32 of them were excluded only for that reason**, and 504 + 32 = 536 exactly (`exclusions.valid_days_without_copy_rule`). 504 is the correct count.
* **Splits.** Default = seasonal weekly blocks (train/train/train/validation/test); alternative = chronological (train 2016 ≤ 12-26, validation/test 2017 from 01-01). Splits are disjoint, excluded days never reach any scenario (new test over all 15 scenarios), and the simulator refuses invalid days. Block split caveat: 12 test and 13 validation days border a training day, so day-to-day weather autocorrelation can leak mildly; the chronological split has no such adjacency.
* **Reproducibility.** Two consecutive builds identical; processed CSV unchanged by the audit (SHA-256 `e3d4e6c7e8cc…`); raw checksums verified by tests. **Defect fixed:** the pushed `build_metadata.json` had been regenerated on Windows with `data\raw\…` keys, so `test_build_metadata_records_inputs` failed on Linux (1 failed / 40 passed on the pushed commit). The builder now writes POSIX paths and the test asserts it. `.gitattributes` added so Git cannot rewrite line endings of checksummed data on Windows clones.

### Issue E — Energy balance and physical simulator
Verified by code reading and tests: per-step identity `pv_used + import + discharge = load_served + charge + export` asserted at 1e-9 kWh (observed max 8.9e-16); PV attribution load → battery → grid, with voluntary/forced curtailment separated; import/export limits with grid charging dropped before load shedding and battery discharge dropped before PV curtailment; power and SOC clipping with √0.9 efficiencies (simulated RTE 0.900000); fade only on discharge; unmet load only under outage or a binding limit; outage → import = export = 0 with automatic backup (75.4 % of outage-window load served, 14/99 days with unmet load, synthetic test). KPI definitions hardened (E2).
**SOC reset.** Carrying SOC across consecutive days and re-initialising after excluded gaps is correct: the excluded days are unobserved, so the battery state after them is unknown. Restart choice changes the 504-day net cost by up to 78 € (52 restarts) without changing controller rankings; it must be one declared value for all controllers. `Scenario.contiguous_blocks()` added.
**Not proven by the energy balance:** hourly resolution (no intra-hour dynamics or netting), constant power limit with no CC/CV taper, no temperature effects, symmetric efficiency split, no inverter standby losses, inflexible demand.

### Issue F — Provenance
| Dataset | Original provider | Obtained from (pinned) | Coverage | Licence | Transformations | Verification level reached |
|---|---|---|---|---|---|---|
| Household | OPSD 2020-04-15 / CoSSMic, ISC Konstanz | `Menuka-Jeewantha/Solar_Forecast@6d42bee` | 2014-12 … 2019-05 (residential4 2015-10 … 2018-02) | CC-BY-4.0 | diff of cumulative meters, load balance, flags, quality mask | L1 full-file checksum vs mirror; L2 5-row prefix match vs publisher (model-mediated extraction); L3 column list/size |
| Prices | Ember (from ENTSO-E) | `PythonCharmers/EnergyData@c7bc739` | 2015-01 … 2026-02 hourly | CC-BY-4.0 (exchange ownership caveat) | none besides UTC indexing; 2017 tariff formula | L1; L3 annual means and negative hours vs BNetzA/Agora |
| Generation mix | Bundesnetzagentur SMARD | same commit | 2015-01 … 2026-01, 15-min | CC-BY-4.0 | DST localisation, hourly sums, 2 filled hours, CI formula | L1; L3 lignite total and CI trend vs Fraunhofer ISE/UBA |
No dataset reached publisher-level checksum verification (L4). The earlier statement that OPSD rows were "compared character-for-character" overstated the evidence and has been corrected in `dataset_selection_report.md` §5, `SOURCES.md` and `acquire_data.sh`.

### Issue G — Handover interface
Person 2 can access PV, demand, prices, carbon intensity, battery state and limits, grid availability, actions, per-step flows, history and all scenarios (verified by tests). Gaps found: no machine-checkable observation boundary, no seeding statement, undocumented NaN at reset, no evaluation protocol for gaps, degradation convention. All are now addressed in `person2_interface_contract.md` (§3, §6, §7, §10) with tests.

---

## D. Changes implemented and committed in `e09dd01`
| File | Change | Reason |
|---|---|---|
| `src/aem/simulator.py` | `OBSERVATION_KEYS`, `ORACLE_KEYS`, `expose_oracle` (default False), `ground_truth()`, valid previous-hour values at t = 0 | Issue B |
| `src/aem/reference_dispatch.py` | reads `sim.ground_truth()` | Issue B (validation rule keeps working without oracle observations) |
| `src/aem/scenarios.py` | `make_simulator(expose_oracle=False)`, `contiguous_blocks()` | Issues B, E3 |
| `src/aem/config.py`, `configs/system.yaml` | `degradation_cost_method` option; default value unchanged; source labels | Issue A |
| `src/aem/data/preprocess.py` | POSIX paths in metadata | Issue D3 |
| `data/processed/build_metadata.json` | regenerated (paths only; hashes unchanged) | Issue D3 |
| `.gitattributes` (new; revised after a Windows staging check) | `data/raw/** -text`; `data/processed/**`, `reports/**/*.csv|json` `text eol=lf`; `.zst`/`.png` binary | Issue D4. The first version marked *generated* files `-text` too, which disabled Git's CRLF→LF normalisation; Windows-built CSVs (CRLF) were then staged verbatim and `git diff --cached --check` flagged every line |
| `src/aem/data/preprocess.py`, `scripts/run_validation.py`, `scripts/audit_checks.py`, `scripts/extract_smard_subset.py` | `lineterminator="\n"` / `newline="\n"` (verbatim `newline=""` for the SMARD subset) | Issue D4: identical bytes on every OS |
| `scripts/run_validation.py` | KPI definitions from flow attribution; definitions recorded | Issue E2 |
| `scripts/audit_checks.py` (new) | reproducible audit evidence | all issues |
| `scripts/acquire_data.sh`, `data/raw/SOURCES.md` | accurate verification wording | Issue F |
| `tests/test_simulator.py` | +7 tests (oracle boundary ×3, prev values ×1, reference rule, scenario/excluded days, blocks) | B, D, E3 |
| `tests/test_battery.py` | +2 tests (degradation conventions, fade only on discharge) | A |
| `tests/test_data.py` | POSIX-path assertion; LF-writer regression test (simulates `os.linesep = "\r\n"`) | D3, D4 |
| `reports/person1/*` | contract, assumptions, selection, validation, implementation, completion reports updated; this report; `audit_evidence.json`; regenerated `validation_metrics.json` and `validation_per_day.csv` | consistency with implementation |
Unchanged: raw data, processed CSVs, physics models, dispatch logic, splits, scenarios, figures.

## E. Validation results (all executed in this audit)
| Command | Result |
|---|---|
| `python -m pytest -q` on the pushed commit (before changes) | **1 failed, 40 passed** (metadata path) |
| `python -m pytest -q` after changes | **51 passed** (16 battery, 25 simulator, 10 data) |
| `python scripts/build_dataset.py` | 17,544 rows; 731 days; 504 valid; train 305 / validation 100 / test 99 / excluded 227 (chronological 182 / 75 / 247) |
| `python scripts/run_validation.py` | max balance residual 8.9e-16 kWh; SOC [0.0, 1.0]; 0 simultaneous charge/discharge hours; RTE 0.900000; idle net-exchange error 0.0 kWh; autarky 38.75 % → 63.05 %; self-consumption 21.3 % → 39.3 %; outage served 75.43 % |
| `python scripts/audit_checks.py` | all evidence above; two builds identical |
Not run: anything on Windows (no access to the user's machine); the fixes target the Windows-specific defects found in the pushed files.

## F. Remaining risks
| Risk | Blocks Person 2? |
|---|---|
| Degradation convention changes the economic sign of storage | No — Person 2 must declare convention and weight, report both |
| 37.8 MWh lifetime and €1,300/kWh are assumptions (warranty text from 2025, secondary price source) | No |
| Single household; no December test days | No — disclose; per-season reporting |
| Hourly netting (6.6 % of import) | No — disclose |
| Average direct CO2 intensity, ≈ 13 % below UBA national factor | No — disclose; not a marginal-emission study |
| Block split mild adjacency leakage | No — use the chronological split for generalisation claims |
| Provenance at mirror + sample/statistic level, not publisher checksum | No — reproducible; re-verify if publisher access becomes available |
| RL libraries were unavailable in the audit environment | No for Person 1; Person 2 must confirm gymnasium/torch where training runs |

## G. Person 2 handover instructions
1. **Interface:** `aem.load_scenario(name).make_simulator()`; actions via `ControlAction`; per-step results in `StepResult.flows`; contract = `reports/person1/person2_interface_contract.md`.
2. **Data/scenarios:** train on `base_train` (or `weekly_train` / `chrono_train`); tune on `base_validation`; report final results on `base_test` **and** `chrono_test`; robustness via the `*_test` scenarios (synthetic ones labelled as such). Never sample validation/test days during training.
3. **Permitted observations:** keys in `OBSERVATION_KEYS` plus `sim.known_prices_ahead(n)`. Handle NaN in `*_prev_*` at t = 0.
4. **Must not leak:** `ground_truth()` / `oracle_*`, `sim.data`, `sim.pv/demand/grid` arrays, future rows of the processed CSV. A perfect-forecast agent is allowed only as a separately labelled experiment (`expose_oracle=True`).
5. **Assumptions to handle in experiment design:** end-of-episode stored energy (terminal SOC value, carry-over or multi-day episodes); degradation convention and weight (report both conventions); restart SOC after excluded gaps identical for all controllers (`contiguous_blocks()`); costs exclude degradation unless added explicitly; emissions count imports only.
6. **Limitations to disclose in final evaluation:** single household (Konstanz, 2016–17); hourly netting; no December test days; 2017 tariff components for 2016; average direct-CO2 intensity of public generation; warranty-based degradation; synthetic outage/price-volatility scenarios; data obtained from pinned mirrors verified by checksum, sample rows and published statistics.

## H. Final recommendation
**Can Person 2 start implementation safely using the current Person 1 deliverables at `e09dd01`? — YES.**

Evidence: the physical simulator conserves energy to machine precision and enforces every battery and grid constraint under random actions (E1); the data counts are reproducible and explained (D1, D5); the one issue that could silently invalidate RL results (oracle leakage, B1) is fixed and guarded by tests; the reproducibility defect that broke the test suite on non-Windows machines (D3, D4) is fixed; and every remaining limitation is quantified and has a stated experimental mitigation, none of which requires Person 1 rework. Without these changes the answer would be *no*, because of B1 and D3.

**Stopping here. Person 2 has not been started; awaiting your explicit approval.**
