# Stage 0 — Project Plan

**Project:** Adaptive Energy Management for Renewable Energy Systems
**Scope:** one residential prosumer: rooftop solar PV + battery (BESS) + household demand + grid (import and export). No wind of any kind.

---

## 1. System architecture

```
                         ┌───────────────────────────── Person 1 ─────────────────────────────┐
 real-world data         │  data pipeline              physical models          simulator     │
 ─────────────────       │  ─────────────              ───────────────          ─────────     │
 OPSD/CoSSMic household ─┼─► PV + meter readings ──►   PV model (measured)  ─┐                 │
   (Konstanz, DE)        │   derived load       ──►    demand model         ─┤                 │
 Ember day-ahead prices ─┼─► dynamic retail tariff ─►  grid/tariff model    ─┼─► EnergySystem  │
   (ENTSO-E, DE-AT-LU)   │   EEG feed-in tariff                              │   Simulator     │
 SMARD generation mix   ─┼─► hourly carbon intensity ─► emissions model     ─┤   reset()/step()│
   (Bundesnetzagentur)   │                             battery model (SOC,   ─┘   energy balance│
 Tesla Powerwall 2 spec ─┼──────────────────────────►  limits, η, fade)           + scenarios  │
                         └──────────────────────────────────────────┬─────────────────────────┘
                                                                    │ interface contract
                         ┌───────────────────────────── Person 2 ───▼─────────────────────────┐
                         │ Gymnasium-style env · MDP · ≥2 interacting agents · ≥2 RL algos     │
                         └───────────────────────────────────────────┬─────────────────────────┘
                         ┌───────────────────────────── Person 3 ────▼────────────────────────┐
                         │ baselines · ≥2 evaluation methods · ≥2 XAI methods · robustness ·   │
                         │ demo · final reports · compliance audit                            │
                         └────────────────────────────────────────────────────────────────────┘
```

Time step: 1 hour. All energy flows in kWh per hour (numerically equal to average kW).

## 2. Responsibility matrix

| Area | Person 1 — Data & physical system | Person 2 — RL & multi-agent | Person 3 — Evaluation, XAI, delivery |
|---|---|---|---|
| Real-world data search, download, validation | **Owns** | uses processed data only via simulator | audits provenance |
| Preprocessing pipeline, data dictionary | **Owns** | – | – |
| PV, battery, demand, grid, tariff, emissions models | **Owns** | must not change physics | – |
| Integrated simulator, energy balance, scenarios | **Owns** | consumes through interface contract | uses scenarios for robustness |
| Physical tests and validation report | **Owns** | runs integration tests | re-runs in final audit |
| Gymnasium environment, MDP, state/action/reward | – | **Owns** | reviews |
| ≥2 agents, roles, interaction mechanism | – | **Owns** | explains with XAI |
| ≥2 RL algorithms, training, logs, checkpoints | – | **Owns** | evaluates |
| Algorithm comparison under identical conditions | – | **Owns** (training-side) | **Owns** (final evaluation) |
| Baseline controllers | provides reference dispatch used in physics validation only | – | **Owns** |
| ≥2 evaluation methods, energy KPIs | provides KPI quantities | – | **Owns** |
| ≥2 XAI methods on trained agents | – | exposes policies/Q-values | **Owns** |
| Robustness experiments | defines stress scenarios | – | **Owns** |
| Demo, final reports, compliance matrix | Person 1 reports | Person 2 reports | **Owns** final |

## 3. Dependencies

Person 1 → Person 2 → Person 3 (strictly sequential).

* Person 2 starts only from `reports/person1/person2_interface_contract.md` and the passing Person 1 test suite.
* Person 3 starts only from Person 2's trained checkpoints, logs and documentation.
* Any change to physics requested by Person 2/3 goes through a documented change to Person 1's code and tests (not silent edits).

## 4. Folder structure

```
adaptive-energy-management/
├── README.md                 how to install, rebuild data, run tests
├── requirements.txt
├── configs/
│   ├── system.yaml           physical + tariff + emission parameters (all sourced)
│   └── scenarios.yaml        named scenarios (splits, stress tests)
├── data/
│   ├── raw/                  original files exactly as acquired + SOURCES.md + checksums
│   └── processed/            hourly model-ready dataset + day index (built by script)
├── src/aem/                  Python package
│   ├── config.py
│   ├── data/                 loaders, preprocessing, carbon intensity, tariff, quality
│   ├── models/               pv, battery, demand, grid
│   ├── simulator.py          EnergySystemSimulator (reset/step)
│   ├── reference_dispatch.py simple rule-based dispatch used for physical validation only
│   └── validation/           solar geometry, energy-balance audit
├── scripts/                  acquire_data.sh, build_dataset.py, run_validation.py
├── tests/                    pytest suite
├── reports/person1/          the six Person 1 reports + figures
├── (person2/ , person3/)     created in later stages
└── docs/                     this plan
```

## 5. Implementation sequence

| Stage | Steps |
|---|---|
| 0 | plan (this document) |
| 1 (Person 1) | data search → download → inspect → select → preprocess → models → simulator → tests → validation → reports → handover. **STOP.** |
| 2 (Person 2) | review contract → Gymnasium env → MDP → agents → algorithms → training → comparison → tests → docs. **STOP.** |
| 3 (Person 3) | baselines → evaluation → XAI → robustness → demo → final reports → compliance audit. |

## 6. Deliverables per person

* **Person 1:** raw data + provenance, processed dataset, data dictionary, dataset selection report, PV/battery/demand/grid models, simulator, automated tests, physical validation report, technical assumptions, Person 2 interface contract, completion report.
* **Person 2:** RL environment, state/action/reward definitions, ≥2 agents with interaction, ≥2 RL algorithms, training scripts, checkpoints, logs, quantitative comparison, tests, documentation.
* **Person 3:** evaluation framework, baselines, ≥2 evaluation methods, ≥2 XAI methods with real explanations, robustness experiments, tables/graphs, demo, implementation + final reports, compliance matrix.

## 7. Risks and validation criteria

| Risk | Mitigation | Validation criterion |
|---|---|---|
| Original data hosts unreachable from the build environment | acquire from version-controlled mirrors; verify against the original host by spot-checks and against independently published statistics | spot-check rows identical; annual statistics within stated tolerance |
| Gaps / interpolation in household meters | keep provider flags; derive day-validity mask; never silently fill | all simulated hours come from valid days; tests enforce |
| Time-zone / DST misalignment between sources | everything stored in UTC; local time only derived; solar-geometry check on PV timing | PV energy-weighted centre within ±30 min of computed solar noon |
| Physically impossible flows | single signed battery setpoint; clipping by SOC/power; explicit balance residual | |residual| < 1e-9 kWh every step; SOC within bounds; no simultaneous charge/discharge |
| Scope creep (wind, forecasting) | wind series from the national mix only enter the grid carbon-intensity denominator; no forecasting models | scope audit in reports |
| Missing RL libraries in the build environment (no network for pip here) | Person 1 code uses numpy/pandas only; Person 2 must check `gymnasium`/`torch` availability and pick accordingly | `pytest` passes with numpy, pandas, pyyaml only |
| Monetised battery degradation dominates economics | report capacity fade (kWh) and monetised cost separately; weighting is a Person 2 design decision | both quantities in every step output |
