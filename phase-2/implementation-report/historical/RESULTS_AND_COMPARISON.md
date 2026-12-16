# Results and comparison

## Protocol

Six CPU runs each used 32,768 training interactions and one of the same three seeds (17, 29, 43). Four snapshots per seed were evaluated on normal and outage validation blocks. The mean of their reward per hour selected a checkpoint. Each final scenario used the same 2,377 hours from 99 valid, held-out days. Complete contiguous blocks share physical parameters and initial conditions across policies. A block reset uses nominal 13.5 kWh and 50% SOC unless a scenario says otherwise.

The learning curves display training reward per episode and hour. Validation reward improved by 0.365 ± 0.382 per hour between first and last snapshot for MAPPO and by 0.447 ± 0.091 for Double DQN. The final interval changed by +0.008 ± 0.038 and −0.084 ± 0.147 respectively. Differences are descriptive across three seeds. Validation and test results do not establish convergence or generalization to other households.

| Algorithm | Selected steps, seeds 17 / 29 / 43 | Mean runtime in seconds ± SD |
| --- | --- | ---: |
| MAPPO | 24,576 / 24,576 / 32,768 | 70.59 ± 2.76 |
| Independent Double DQN | 24,576 / 24,576 / 32,768 | 70.50 ± 2.58 |

## Method 1 — held-out operation

| Controller | Net operating bill EUR | Import CO₂ kg | PV autarky | Demand served |
| --- | ---: | ---: | ---: | ---: |
| Idle reference | −64.68 | 417.89 | 42.06% | 100% |
| MAPPO | −43.74 ± 22.43 | 443.62 ± 44.56 | 42.06% ± 0.00 pp | 100% |
| Independent Double DQN | −65.81 ± 7.92 | 384.31 ± 31.34 | 44.16% ± 3.68 pp | 100% |

Negative bills indicate net export credit. Double DQN lowered the operating bill by €1.13 and import emissions by 33.58 kg relative to idle. It increased known local PV supply by 2.11 percentage points of demand. The mean Double DQN demand mix was 44.16% known PV, 50.72% known grid and 5.12% from unknown starting inventory. Known PV autarky counts the audited contribution and makes no assumptions about the block's starting energy.

Double DQN averaged €13.47 in wear under capacity-loss-value and €67.36 under replacement-throughput pricing. Its base bill plus wear was −€52.33 and €1.56 respectively, compared with −€64.68 for idle. Its base operating bill was €22.07 ± €18.82 lower than MAPPO's in paired comparisons, but the paired shared reward difference was −0.0016 ± 0.0068 per hour, reflecting the complete objective. MAPPO's base policies selected no discharge and incurred zero throughput wear. Full results include grid import/export, battery use, served load, curtailment, reward terms and the two degradation conventions.

## Method 2 — robustness

The regular synthetic outage is 17:00–21:00 Europe/Berlin, for 396 test hours. The high-load condition scales demand by 1.3. Low PV scales generation by 0.5. The aged-battery stress starts at 80% nominal usable capacity under the same extrapolation policy. Additional outage cases reset at 20% and 80% SOC.

| Outage scenario | Idle unmet load kWh | MAPPO unmet load kWh | Double DQN unmet load kWh |
| --- | ---: | ---: | ---: |
| 20% initial SOC | 122.70 | 54.14 ± 62.61 | 22.79 ± 1.78 |
| 50% initial SOC | 101.06 | 45.59 ± 51.25 | 21.05 ± 1.81 |
| 80% initial SOC | 81.85 | 37.91 ± 41.26 | 20.26 ± 2.22 |

At 50% SOC, idle, MAPPO and Double DQN served 164.96, 220.43 and 244.98 kWh during outage hours. Their outage battery discharges were 78.72, 134.19 and 158.74 kWh. Double DQN averaged 24.55 ± 49.72 kWh less unmet demand than MAPPO across paired seeds. Neither controller consistently met all outage demand, and the best individual policy can differ from the seed-average ranking. Higher initial SOC reduced mean unmet load for all controllers under this schedule. Low PV materially increased net operating costs, and the high-load condition raised import emissions. All controllers met demand in the grid-available aged, high-load and low-PV test scenarios.

The independent open-loop physical audit checked 16,639 hours, including 1,188 outage hours across three variants. The largest accounting residual across all checks was 4.66 × 10⁻¹⁵ kWh against a tolerance of 10⁻⁹ kWh. In the 168-hour seed-17 demo block, both algorithms covered 28 outage hours without unmet load. This demo is one block and the full-split stress table reflects the broader result.

## Optional XAI

The six selected controllers yielded 112 counterfactuals. The saved source and alternative observations were replayed against each respective checkpoint and both predicted actions matched all saved labels. MAPPO supplied no base-test examples of selected discharge. Double DQN supplied discharge examples for all three seeds. The feature substitution method explains the greedy decision under matched observed input groups. It cannot establish the outcome of executing an alternative action. This functionality is Phase 3 readiness.

[Complete benchmark](../../../artifacts/person2/final_optimization/evaluation/benchmark_report.md) · [Paired seed records](../../../artifacts/person2/final_optimization/evaluation/paired_seed_differences.csv) · [All figures](../../../artifacts/person2/final_optimization/figures) · [Counterfactual CSV](../../../artifacts/person2/final_optimization/xai/counterfactual_examples.csv)
