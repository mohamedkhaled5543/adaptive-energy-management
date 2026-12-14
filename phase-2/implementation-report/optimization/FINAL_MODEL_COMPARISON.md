# Final model comparison · 14 December 2026

**Decision: retain both archived policies.** Neither challenger passed the preregistered validation, fresh-seed confirmation, and reliability gates. The MAPPO challenger is promising on mean outage demand, but its gains were inconsistent across seeds. The wider Double DQN did not reproduce its screening gain on the reserved stresses.

## Experiment accounting

| Stage | Runs completed | Actual transitions | Approved stage ceiling |
| --- | ---: | ---: | ---: |
| Screening | 32 | 262,144 | 262,144 |
| Promotion | 18 | 589,824 | 589,824 |
| Confirmation | 32 | 1,761,280 | 2,097,152 |
| **Total** | **82** | **2,613,248** | **2,949,120** |

Training took approximately 24 minutes from the experiment manifest to the locked confirmation roster. The reserved condition panel was evaluated only after the roster was sealed. Every controller used the same 28 late-2017 dates, episode blocks, initial conditions, outage masks, reward, and physical constraints. These dates appeared in the older seasonal benchmark. The new evidence concerns reserved **synthetic conditions**, not a new observational household or time series.

The archived models have three seeds per algorithm. Refits and challengers have eight matched fresh training seeds per algorithm. Idle is a single deterministic comparator. The connected panel covers 673 hours per policy, including the autumn clock change. The joint stress panel combines the low- and high-opening-SOC cases, 1,346 simulated hours per policy.

## Reserved stress results

Mean ± sample SD where shown. Net bill is import charges minus export revenue. The wear-inclusive bill uses the project’s capacity-loss valuation.

| Controller | Reward/hour | Unmet outage kWh | Outage served | Net bill EUR | Net bill plus wear EUR | Import CO₂ kg |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Idle | −2.135 | 143.51 | 45.00% | −12.34 | −12.34 | 132.85 |
| Archived MAPPO | −1.487 ± 0.826 | 98.86 ± 57.24 | 62.11% | −8.10 | 2.45 | 134.19 |
| Refit MAPPO control | −1.665 ± 0.427 | 109.56 ± 30.68 | 58.01% | 11.15 | 20.62 | 130.54 |
| MAPPO challenger | −1.311 ± 0.547 | 85.36 ± 37.74 | 67.29% | 14.61 | 29.23 | 129.73 |
| Archived Double DQN | −0.661 ± 0.157 | 42.08 ± 10.68 | 83.87% | 9.99 | 20.64 | 147.88 |
| Refit Double DQN control | −1.217 ± 0.458 | 80.48 ± 31.54 | 69.15% | −2.10 | 4.48 | 137.73 |
| Double DQN challenger | −1.253 ± 0.486 | 82.84 ± 33.53 | 68.25% | −2.14 | 4.68 | 136.53 |

| Controller | All demand served | PV autarky | Battery discharge kWh |
| --- | ---: | ---: | ---: |
| Idle | 83.82% | 48.31% | 0.00 |
| Archived MAPPO | 88.85% | 50.83% | 113.64 |
| Refit MAPPO control | 87.65% | 49.06% | 102.00 |
| MAPPO challenger | 90.38% | 53.27% | 157.45 |
| Archived Double DQN | 95.26% | 53.87% | 114.64 |
| Refit Double DQN control | 90.93% | 50.61% | 70.87 |
| Double DQN challenger | 90.66% | 50.83% | 73.44 |

In the connected reserved case, all policies served all demand. Archived MAPPO, its challenger, archived Double DQN and its challenger averaged bills of −€80.02, −€52.43, −€74.35 and −€79.63 respectively, versus −€76.29 for idle. The corresponding mean imported emissions were 53.08, 54.47, 58.98 and 51.04 kg CO₂, versus 63.07 for idle. These are scenario comparisons with unequal archival and fresh seed counts.

## Matched confirmation and promotion

Positive reward differences favor the challenger. Negative unmet differences favor the challenger. Intervals are descriptive paired 95% t intervals across eight independent training seeds. The preregistered one-sided exact paired sign-flip threshold was 0.025 per algorithm, conditional on sign exchangeability.

| Challenger minus its refit control | Selected validation reward/hour difference | Reserved reward/hour difference | Paired 95% interval | One-sided p | Mean outage unmet difference | Worst seed outage served difference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MAPPO | +0.23715 | +0.35430 ± 0.59274 | [−0.14124, +0.84985] | 0.06250 | −24.20 kWh | −10.85 pp |
| Double DQN | +0.14319 | −0.03605 ± 0.35600 | [−0.33368, +0.26158] | 0.54688 | +2.36 kWh | −22.11 pp |

- **MAPPO:** mean reserved unmet demand improved relative to both its refit and archive. The paired reward interval crossed zero, the exact test missed the threshold, and one seed lost more than the allowed one percentage point of outage coverage. Its development and fresh validation reliability gates also failed.
- **Double DQN:** the width-96 challenger was stronger on the promotion panel, then missed the fresh validation reliability gate. On reserved stresses, it left 2.36 kWh more unmet demand than its refit and 40.76 kWh more than the archived Double DQN. Its small operating-bill difference of −€0.04 versus the refit became +€0.20 after wear. The archive remains the best outage performer in this panel.
- **Budget and safety:** 78,741 evaluation hours across 39 controller runs passed the SOC, charge/discharge, connected-grid, islanded-grid, battery-origin, and AC balance audit. The largest residual was 4.88 × 10⁻¹⁵ kWh against a 10⁻⁹ kWh tolerance. The final warning-as-error suite returned 108 passed in 10.75 s. Dataset fingerprints and the historical submission archive matched the prior records.

[All absolute KPIs and SDs](../../../artifacts/person2/advanced_optimization/run_2026-12-14/reserved_evaluation/aggregate_kpis.csv) · [Paired KPI summary](../../../artifacts/person2/advanced_optimization/run_2026-12-14/reserved_evaluation/paired_kpi_summary.csv) · [Individual matched seeds](../../../artifacts/person2/advanced_optimization/run_2026-12-14/reserved_evaluation/paired_seed_differences.csv) · [Promotion gates](../../../artifacts/person2/advanced_optimization/run_2026-12-14/reserved_evaluation/confirmation_gates.csv) · [Physical audit](../../../artifacts/person2/advanced_optimization/run_2026-12-14/reserved_evaluation/physical_audit.csv)

![Reserved stress comparison with per-seed points](../../../artifacts/person2/advanced_optimization/run_2026-12-14/reserved_evaluation/reserved_comparison.png)

![Fresh-seed validation curves with comparable training budget and early stopping traces](../../../artifacts/person2/advanced_optimization/run_2026-12-14/reserved_evaluation/validation_curves.png)
