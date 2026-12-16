# Phase 2 results analysis

## Operational KPI evaluation

Every row is a full 2,377-hour held-out simulation. Learned policies are summarized across three seeds as mean ± sample SD where shown. Idle is a deterministic benchmark.

| Scenario | Controller | Operating bill, EUR | Import CO₂, kg | PV autarky | PV utilization | Served load | Unmet load, kWh |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Real-data base | Idle | −64.68 | 417.89 | 42.06% | 100.00% | 100.00% | 0.00 |
| Real-data base | MAPPO | −43.74 ± 22.43 | 443.62 ± 44.56 | 42.06% | 99.99% | 100.00% | 0.00 ± 0.00 |
| Real-data base | Double DQN | −65.81 ± 7.92 | 384.31 ± 31.34 | 44.16% | 97.90% | 100.00% | 0.00 ± 0.00 |
| Synthetic evening outage | Idle | −85.68 | 334.70 | 43.32% | 94.59% | 93.39% | 101.06 |
| Synthetic evening outage | MAPPO | −40.90 ± 51.83 | 390.68 ± 96.95 | 44.53% | 92.45% | 97.02% | 45.59 ± 51.25 |
| Synthetic evening outage | Double DQN | −77.64 ± 18.71 | 315.51 ± 18.06 | 51.06% | 95.06% | 98.62% | 21.05 ± 1.81 |

| Scenario | Controller | Grid dependency | Capacity fade, kWh | Capacity-loss wear, EUR | Outage demand served, kWh |
| --- | --- | ---: | ---: | ---: | ---: |
| Real-data base | Idle | 57.94% | 0.00000 | 0.00 | — |
| Real-data base | MAPPO | 57.94% | 0.00000 | 0.00 | — |
| Real-data base | Double DQN | 50.72% | 0.01036 | 13.47 | — |
| Synthetic evening outage | Idle | 46.19% | 0.00562 | 7.31 | 164.96 |
| Synthetic evening outage | MAPPO | 49.04% | 0.00959 | 12.46 | 220.43 |
| Synthetic evening outage | Double DQN | 41.28% | 0.02168 | 28.18 | 244.98 |

The AC round-trip efficiency parameter was 90% for all scenarios and policies. This is a physical model input. Unknown reset inventory is tracked separately, so the autarky and grid-dependency shares can sum to less than the served fraction. Discharge during outage backup contributes to wear including for idle.

On real-data base days, Double DQN reduced net bill by €1.13 and imported emissions by 33.58 kg versus idle, with all load served. The net bill plus wear was −€52.33 under capacity-loss pricing or €1.56 under replacement-throughput pricing, versus −€64.68 for idle. Thus the base energy-bill reduction did not translate into savings after modeled wear.

Under the evening outage, the tested learned policies averaged lower unmet demand than idle. With 20% initial SOC, unmet demand was 122.70 kWh for idle, 54.14 kWh for MAPPO and 22.79 kWh for Double DQN. With 80% initial SOC those values were 81.85, 37.91 and 20.26 kWh. Aged battery, high demand and low PV cases served all demand in the grid-available test windows. The independent physical audit covered 16,639 scenario-hours and measured a maximum accounting residual of 4.66 × 10⁻¹⁵ kWh against a 10⁻⁹ kWh tolerance.

## Paired multi-seed comparison

Values are Double DQN minus MAPPO across matching seeds. Negative values mean lower bill, fewer emissions or lower unmet demand.

| Scenario | Net bill, EUR | Import CO₂, kg | Unmet demand, kWh | Shared reward per hour |
| --- | ---: | ---: | ---: | ---: |
| Real-data base | −22.07 ± 18.82 | −59.31 ± 28.98 | 0.00 ± 0.00 | −0.0016 ± 0.0068 |
| Synthetic evening outage | −36.74 ± 56.11 | −75.17 ± 82.85 | −24.55 ± 49.72 | +0.2130 ± 0.3910 |

The outage comparison exhibits substantial seed dependence. The component costs and reliability penalties can move in different directions, so neither operating cost alone nor reward alone establishes a general ranking. Mean validation reward per hour improved by 0.365 ± 0.382 for MAPPO and 0.447 ± 0.091 for Double DQN between the first and final logged validation snapshots. This provides training progress evidence and leaves convergence open.

![Observed unmet demand for each matched seed and paired outage differences](../../../reports/person2/figures/phase_2_paired_outage.png)

![Validation reward per hour across checkpoints and seeds](../../../artifacts/person2/final_optimization/figures/training_stability.png)

## Figure index and evidence

- [Reward comparison](../../../artifacts/person2/final_optimization/figures/reward_comparison.png) · [Operating cost](../../../artifacts/person2/final_optimization/figures/operational_cost_comparison.png) · [Import emissions](../../../artifacts/person2/final_optimization/figures/emissions_comparison.png)
- [Reliability](../../../artifacts/person2/final_optimization/figures/reliability_comparison.png) · [Battery degradation](../../../artifacts/person2/final_optimization/figures/battery_degradation_comparison.png) · [PV autarky and utilization](../../../artifacts/person2/final_optimization/figures/energy_autarky_and_pv_utilization.png)
- [All scenarios](../../../artifacts/person2/final_optimization/evaluation/benchmark_report.md) · [Seed-level results](../../../artifacts/person2/final_optimization/evaluation/seed_comparison.csv) · [Mean and SD](../../../artifacts/person2/final_optimization/evaluation/algorithm_comparison.csv) · [Paired summaries](../../../artifacts/person2/final_optimization/evaluation/paired_seed_summary.csv)
