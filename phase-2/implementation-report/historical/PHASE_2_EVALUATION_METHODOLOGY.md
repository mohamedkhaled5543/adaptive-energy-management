# Phase 2 evaluation methodology

## Method 1 · Held-out operational KPI evaluation

All controllers run the same complete contiguous blocks of 99 held-out days, 2,377 hourly decisions per scenario. Each block starts with 50% battery SOC and 13.5 kWh usable capacity unless the scenario varies those values. Idle, MAPPO and Independent Double DQN share the simulator, objective, physical parameters and data. Evaluation policies select greedy actions. Idle requests zero battery setpoint and retains automatic inverter backup during outages.

| Case | What comes from the observed series | Simulation change |
| --- | --- | --- |
| Base test | Measured household demand and PV profiles, historical tariff and grid-carbon inputs | Standard battery and controller simulation under grid availability |
| Evening outage | Same held-out base series | Grid disconnected 17:00–21:00 Europe/Berlin, 396 hours total |
| Outage at low/high initial SOC | Same held-out base series | Same outage schedule, reset SOC at 20% or 80% |
| High demand | Same held-out days | Demand multiplied by 1.3 |
| Low PV | Same held-out days | PV generation multiplied by 0.5 |
| Aged battery | Same held-out days | Initial usable capacity set to 80% of nominal |

The base scenario is a simulated controller evaluation on real-data inputs. Outages and other stress interventions are synthetic. Training uses only the seasonal training split. Selection uses the independent validation split, with equally weighted normal and outage reward per hour.

| KPI | Definition |
| --- | --- |
| Net operating bill, EUR | Import bill minus export revenue, summed across hours. Negative values indicate a net credit. |
| Import emissions, kg CO₂ | Imported electricity times its grid-carbon intensity, summed. Export displacement is excluded. |
| PV energy autarky | PV direct-to-load plus PV-origin battery discharge to load, divided by demand. |
| Grid dependency | Direct grid supply plus grid-origin battery supply to load, divided by demand. |
| PV utilization | Used PV divided by available generation. Used PV includes exported PV. |
| Served fraction and unmet demand | Served energy divided by demand, and absolute unmet kWh. |
| Degradation | Physical fade in usable kWh and wear valued under each configured accounting convention. |
| Battery efficiency | Configured AC round-trip efficiency of 90%, implemented as symmetric one-way efficiencies. This is a model parameter, not an inferred efficiency from aggregate charge and discharge. |
| Outage performance | Outage hours, served and unmet demand, battery discharge and served fraction during unavailable-grid hours. |

Demand reconciles to local PV, known grid, unknown initial storage, and unmet energy. The code sums energy flows across blocks before calculating ratios and records undefined ratios as blank when denominators are zero. [KPI code](../../../src/aem/rl/evaluation.py) · [Evaluation entry point](../../../scripts/person2/evaluate.py) · [Protocol and fingerprints](../../../artifacts/person2/final_optimization/evaluation/evaluation_protocol.json)

## Method 2 · Paired multi-seed comparative evaluation

Each learned algorithm uses seeds 17, 29, and 43 with the same training budget, observation interface, reward, and split. The aggregation operates on full-split controller totals, reporting the per-algorithm arithmetic mean and sample standard deviation. To compare learned controllers it subtracts MAPPO from Double DQN for the same scenario and training seed, then reports the mean and sample SD of those paired differences. The single deterministic idle reference is a benchmark value without a seed SD.

There are three independent training seeds. Variation across hours, contiguous blocks or scenario variants is not treated as additional independent model seeds. No statistical significance is inferred. Method 1 answers how controllers behave under different energy conditions. Method 2 shows how algorithm differences depend on training seed. [Comparison code](../../../scripts/person2/compare_algorithms.py) · [Paired seed differences](../../../artifacts/person2/final_optimization/evaluation/paired_seed_differences.csv) · [Results analysis](PHASE_2_RESULTS_ANALYSIS.md)
