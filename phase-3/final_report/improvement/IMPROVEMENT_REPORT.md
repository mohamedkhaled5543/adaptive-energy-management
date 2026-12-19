# Comprehensive improvement report

Protocol: `PROTOCOL.md` in this folder (written before the experiments, with two dated
amendments made before any test use). Test data was never used for
hyperparameter, checkpoint, or configuration selection. Original
checkpoints and tables are preserved and reported alongside new results.

## 1. MAPPO audit and improvement (validation only)

Diagnosis: in the original runs actor entropy stayed near its maximum
(battery 1.568/1.609, grid 2.068/2.079), policy loss was ~0, critic loss
averaged 217.6 and pre-clip gradient norm 28.6 against a 0.5 clip. With
one shared optimizer the critic dominated the clipping budget and the
actors barely learned; the original actor learning rate (1e-4) and
4 PPO epochs were also too weak for this reward scale.

Fix (implementation only; task, agents, reward and evaluation unchanged):
separate actor/critic optimizers with per-group clipping, Huber critic
loss, value weight 0.05, actor LR 1e-3, critic LR 3e-4, entropy 0.005,
rollout 1024, 8 epochs, and 50% synthetic-outage training augmentation.

Confirmation at 131,072 steps, seeds 17/29/43 (validation selection score):

- `strong_epochs8`: mean -0.0797 ± 0.0003 (n=3)
- `strong_epochs8_outage50`: mean -0.0643 ± 0.0174 (n=3)

Final MAPPO (5 seeds, 131,072 steps): validation mean -0.0736 ± 0.0266. Original MAPPO validation mean was -0.818; original Double DQN -0.113.

## 2. Final test comparison (evaluated once, after selection froze)

### Base held-out scenario (99 test days)

| Controller | Runs | Net bill EUR | CO2 kg | Unmet kWh | Outage served | Reward/h | Discharge kWh |
|---|---:|---:|---:|---:|---:|---:|---:|
| MAPPO (original) | 3 | -88.03 ± 10.69 | 373.3 ± 20.4 | 0.00 ± 0.00 | —% | 0.0054 ± 0.0039 | 133.2 |
| MAPPO (improved) | 5 | -69.92 ± 23.76 | 339.1 ± 61.3 | 0.00 ± 0.00 | —% | -0.0075 ± 0.0126 | 383.1 |
| Double DQN (original 3 seeds) | 3 | -46.17 ± 4.86 | 412.3 ± 10.1 | 0.00 ± 0.00 | —% | -0.0078 ± 0.0012 | 176.5 |
| Double DQN (5 seeds) | 5 | -51.73 ± 8.47 | 394.6 ± 26.5 | 0.00 ± 0.00 | —% | -0.0057 ± 0.0032 | 200.9 |
| Idle | 1 | -64.68 ± 0.00 | 417.9 ± 0.0 | 0.00 ± 0.00 | —% | 0.0061 ± 0.0000 | 0.0 |
| Causal heuristic | 1 | -50.88 ± 0.00 | 424.2 ± 0.0 | 0.00 ± 0.00 | —% | -0.0021 ± 0.0000 | 189.1 |
| Self-consumption (real-time ref.) | 1 | -128.26 ± 0.00 | 211.9 ± 0.0 | 0.00 ± 0.00 | —% | 0.0223 ± 0.0000 | 456.7 |

### Synthetic evening outage 17:00-21:00

| Controller | Runs | Net bill EUR | CO2 kg | Unmet kWh | Outage served | Reward/h | Discharge kWh |
|---|---:|---:|---:|---:|---:|---:|---:|
| MAPPO (original) | 3 | -101.16 ± 12.17 | 302.0 ± 17.7 | 143.81 ± 16.09 | 45.9% | -1.1966 ± 0.1311 | 143.1 |
| MAPPO (improved) | 5 | -42.74 ± 22.64 | 326.0 ± 56.4 | 1.04 ± 2.09 | 99.6% | -0.0310 ± 0.0254 | 426.7 |
| Double DQN (original 3 seeds) | 3 | -31.32 ± 4.86 | 378.7 ± 12.0 | 16.68 ± 19.95 | 93.7% | -0.1610 ± 0.1663 | 281.3 |
| Double DQN (5 seeds) | 5 | -38.44 ± 10.34 | 357.1 ± 31.2 | 25.74 ± 19.01 | 90.3% | -0.2333 ± 0.1555 | 294.9 |
| Idle | 1 | -85.68 ± 0.00 | 334.7 ± 0.0 | 179.79 ± 0.00 | 32.4% | -1.4936 ± 0.0000 | 0.0 |
| Causal heuristic | 1 | -35.23 ± 0.00 | 394.0 ± 0.0 | 52.78 ± 0.00 | 80.2% | -0.4533 ± 0.0000 | 241.0 |
| Self-consumption (real-time ref.) | 1 | -114.81 ± 0.00 | 179.1 ± 0.0 | 64.41 ± 0.00 | 75.8% | -0.5236 ± 0.0000 | 456.7 |

### Seeded random outage start and duration

| Controller | Runs | Net bill EUR | CO2 kg | Unmet kWh | Outage served | Reward/h | Discharge kWh |
|---|---:|---:|---:|---:|---:|---:|---:|
| MAPPO (original) | 3 | -41.66 ± 8.60 | 332.0 ± 14.5 | 73.33 ± 6.88 | 66.6% | -0.6300 ± 0.0541 | 140.5 |
| MAPPO (improved) | 5 | -7.31 ± 22.73 | 324.7 ± 56.0 | 12.55 ± 6.13 | 94.3% | -0.1420 ± 0.0512 | 415.6 |
| Double DQN (original 3 seeds) | 3 | 9.61 ± 2.79 | 380.4 ± 3.3 | 14.75 ± 14.90 | 93.3% | -0.1589 ± 0.1236 | 237.0 |
| Double DQN (5 seeds) | 5 | 3.09 ± 9.15 | 361.5 ± 26.6 | 19.33 ± 12.73 | 91.2% | -0.1943 ± 0.1038 | 251.3 |
| Idle | 1 | -24.25 ± 0.00 | 366.9 ± 0.0 | 104.98 ± 0.00 | 52.1% | -0.8916 ± 0.0000 | 0.0 |
| Causal heuristic | 1 | 5.71 ± 0.00 | 399.4 ± 0.0 | 26.26 ± 0.00 | 88.0% | -0.2478 ± 0.0000 | 244.1 |
| Self-consumption (real-time ref.) | 1 | -79.94 ± 0.00 | 190.5 ± 0.0 | 40.25 ± 0.00 | 81.6% | -0.3355 ± 0.0000 | 456.7 |

Mean ± SD across seeds; 95% CIs are in `robustness_summary.csv`, paired
per-block bootstrap differences in `paired_bootstrap_improvement.csv`.
Bootstrap intervals describe within-benchmark variability, not population
generalization. Self-consumption is an information-advantaged real-time
reference, not a fair RL comparator.

## 3. Robustness

Full table: `robustness_summary.csv` (fixed outages at 00/06/12/17/20h,
durations 1/2/4/8h, seeded random start/duration, initial SOC 20/80%,
aged battery, reserve SOC, PV 50/150%, load 70/130%, flat tariff, spot
export, doubled price volatility, small/large battery, and a combined
aged-battery + low-PV + high-load outage). Figure:
`figures_robustness_outage.png`.

## 4. Reward ablations (Double DQN, common 65,536-step budget, seeds 17/29)

Policies were selected on validation under their variant reward and
re-evaluated under the original reward. Test rows are reported once
and were not used to choose the final policy.

### base_validation

| Variant | Reward/h | Bill EUR | CO2 kg | Unmet kWh | Discharge kWh |
|---|---:|---:|---:|---:|---:|
| control | -0.0404 | 16.63 | 393.4 | 0.00 | 299.4 |
| double_terminal | -0.0463 | 17.09 | 412.8 | 0.00 | 336.4 |
| no_degradation | -0.0387 | -2.95 | 372.6 | 0.00 | 355.8 |
| no_emissions | -0.0423 | 29.55 | 441.7 | 0.00 | 186.5 |
| no_terminal | -0.0457 | 10.53 | 394.3 | 0.00 | 343.8 |
| unmet10 | -0.0414 | 10.24 | 397.4 | 0.00 | 289.9 |
| unmet40 | -0.0415 | 2.00 | 382.3 | 0.00 | 338.5 |

### outage_validation

| Variant | Reward/h | Bill EUR | CO2 kg | Unmet kWh | Discharge kWh |
|---|---:|---:|---:|---:|---:|
| control | -0.6556 | 13.02 | 337.3 | 73.70 | 359.0 |
| double_terminal | -0.5312 | 18.44 | 362.2 | 57.72 | 394.7 |
| no_degradation | -0.5618 | 3.40 | 332.2 | 62.31 | 397.1 |
| no_emissions | -0.5085 | 29.03 | 387.7 | 55.07 | 315.1 |
| no_terminal | -0.7162 | 8.41 | 341.2 | 80.48 | 372.1 |
| unmet10 | -0.4202 | 18.46 | 359.3 | 44.72 | 351.3 |
| unmet40 | -0.6761 | 3.33 | 333.3 | 75.94 | 380.4 |

### base_test

| Variant | Reward/h | Bill EUR | CO2 kg | Unmet kWh | Discharge kWh |
|---|---:|---:|---:|---:|---:|
| control | 0.0064 | -84.22 | 317.8 | 0.00 | 265.5 |
| double_terminal | 0.0052 | -89.17 | 326.6 | 0.00 | 256.7 |
| no_degradation | 0.0075 | -99.59 | 298.6 | 0.00 | 308.4 |
| no_emissions | 0.0046 | -73.80 | 362.2 | 0.00 | 168.6 |
| no_terminal | 0.0019 | -85.16 | 324.9 | 0.00 | 270.5 |
| unmet10 | 0.0044 | -86.83 | 328.6 | 0.00 | 245.0 |
| unmet40 | 0.0044 | -96.55 | 306.1 | 0.00 | 306.7 |

### outage_stress_test

| Variant | Reward/h | Bill EUR | CO2 kg | Unmet kWh | Discharge kWh |
|---|---:|---:|---:|---:|---:|
| control | -0.4199 | -76.86 | 270.4 | 50.00 | 316.8 |
| double_terminal | -0.4182 | -79.64 | 283.5 | 49.56 | 302.9 |
| no_degradation | -0.4252 | -88.44 | 259.7 | 50.79 | 339.1 |
| no_emissions | -0.4073 | -68.60 | 306.7 | 48.21 | 263.6 |
| no_terminal | -0.5004 | -78.81 | 278.9 | 59.25 | 301.8 |
| unmet10 | -0.3871 | -78.12 | 285.6 | 45.85 | 290.5 |
| unmet40 | -0.4663 | -87.30 | 264.4 | 55.38 | 336.5 |

## 5. Generalization (zero-shot, no retraining)

CoSSMic residential3 and residential6 were built with the same
Phase 1 pipeline (own PV/import/export meters, same prices, carbon,
tariff and battery; household-specific quality filtering and split).
Configuration generalization (battery size/power, PV/load scale) is
in the robustness table.

### DE_KN_residential3_base_test

| Controller | Runs | Net bill EUR | CO2 kg | Unmet kWh | Outage served | Reward/h | Discharge kWh |
|---|---:|---:|---:|---:|---:|---:|---:|
| MAPPO (original) | 3 | 163.87 ± 6.11 | 412.9 ± 14.8 | 0.00 ± 0.00 | —% | -0.1090 ± 0.0055 | 138.0 |
| MAPPO (improved) | 5 | 165.14 ± 29.73 | 356.9 ± 67.5 | 0.00 ± 0.00 | —% | -0.1216 ± 0.0168 | 445.3 |
| Double DQN (original 3 seeds) | 3 | 195.19 ± 4.52 | 447.1 ± 10.5 | 0.00 ± 0.00 | —% | -0.1226 ± 0.0018 | 158.0 |
| Double DQN (5 seeds) | 5 | 187.86 ± 10.59 | 425.6 ± 31.4 | 0.00 ± 0.00 | —% | -0.1206 ± 0.0037 | 200.0 |
| Idle | 1 | 183.60 ± 0.00 | 447.9 ± 0.0 | 0.00 ± 0.00 | —% | -0.1087 ± 0.0000 | 0.0 |
| Causal heuristic | 1 | 184.61 ± 0.00 | 428.6 ± 0.0 | 0.00 ± 0.00 | —% | -0.1139 ± 0.0000 | 207.5 |
| Self-consumption (real-time ref.) | 1 | 102.13 ± 0.00 | 219.8 ± 0.0 | 0.00 ± 0.00 | —% | -0.0832 ± 0.0000 | 469.1 |

### DE_KN_residential3_outage_test

| Controller | Runs | Net bill EUR | CO2 kg | Unmet kWh | Outage served | Reward/h | Discharge kWh |
|---|---:|---:|---:|---:|---:|---:|---:|
| MAPPO (original) | 3 | 104.23 ± 10.27 | 307.4 ± 11.2 | 201.07 ± 28.63 | 34.7% | -1.9180 ± 0.2521 | 144.8 |
| MAPPO (improved) | 5 | 158.64 ± 26.40 | 335.0 ± 64.5 | 12.38 ± 17.24 | 96.0% | -0.2357 ± 0.1652 | 500.5 |
| Double DQN (original 3 seeds) | 3 | 174.53 ± 14.09 | 398.6 ± 24.4 | 17.92 ± 5.01 | 94.2% | -0.2887 ± 0.0481 | 335.4 |
| Double DQN (5 seeds) | 5 | 164.28 ± 19.04 | 368.7 ± 44.6 | 31.96 ± 27.73 | 89.6% | -0.4118 ± 0.2445 | 363.5 |
| Idle | 1 | 112.81 ± 0.00 | 325.2 ± 0.0 | 244.63 ± 0.00 | 20.6% | -2.3097 ± 0.0000 | 0.0 |
| Causal heuristic | 1 | 165.19 ± 0.00 | 386.6 ± 0.0 | 70.54 ± 0.00 | 77.1% | -0.7520 ± 0.0000 | 277.6 |
| Self-consumption (real-time ref.) | 1 | 72.21 ± 0.00 | 163.3 ± 0.0 | 106.07 ± 0.00 | 65.6% | -1.0378 ± 0.0000 | 469.1 |

### DE_KN_residential6_base_test

| Controller | Runs | Net bill EUR | CO2 kg | Unmet kWh | Outage served | Reward/h | Discharge kWh |
|---|---:|---:|---:|---:|---:|---:|---:|
| MAPPO (original) | 3 | 128.58 ± 7.95 | 235.3 ± 12.2 | 0.00 ± 0.00 | —% | -0.1174 ± 0.0045 | 72.6 |
| MAPPO (improved) | 5 | 153.32 ± 4.08 | 260.5 ± 13.0 | 0.00 ± 0.00 | —% | -0.1461 ± 0.0124 | 250.9 |
| Double DQN (original 3 seeds) | 3 | 167.45 ± 5.30 | 290.4 ± 9.3 | 0.00 ± 0.00 | —% | -0.1430 ± 0.0021 | 111.9 |
| Double DQN (5 seeds) | 5 | 167.66 ± 4.36 | 286.4 ± 8.6 | 0.00 ± 0.00 | —% | -0.1446 ± 0.0057 | 128.4 |
| Idle | 1 | 140.79 ± 0.00 | 254.2 ± 0.0 | 0.00 ± 0.00 | —% | -0.1150 ± 0.0000 | 0.0 |
| Causal heuristic | 1 | 165.35 ± 0.00 | 294.8 ± 0.0 | 0.00 ± 0.00 | —% | -0.1346 ± 0.0000 | 116.6 |
| Self-consumption (real-time ref.) | 1 | 126.37 ± 0.00 | 216.5 ± 0.0 | 0.00 ± 0.00 | —% | -0.1101 ± 0.0000 | 84.4 |

### DE_KN_residential6_outage_test

| Controller | Runs | Net bill EUR | CO2 kg | Unmet kWh | Outage served | Reward/h | Discharge kWh |
|---|---:|---:|---:|---:|---:|---:|---:|
| MAPPO (original) | 3 | 96.43 ± 8.50 | 183.2 ± 12.7 | 96.24 ± 7.27 | 48.7% | -1.3848 ± 0.0915 | 75.2 |
| MAPPO (improved) | 5 | 151.44 ± 1.72 | 257.1 ± 12.4 | 0.21 ± 0.46 | 99.9% | -0.1510 ± 0.0149 | 277.6 |
| Double DQN (original 3 seeds) | 3 | 153.64 ± 6.49 | 268.6 ± 7.5 | 19.66 ± 13.36 | 89.5% | -0.4043 ± 0.1798 | 166.8 |
| Double DQN (5 seeds) | 5 | 153.18 ± 9.51 | 263.2 ± 13.7 | 23.56 ± 17.43 | 87.4% | -0.4564 ± 0.2263 | 173.7 |
| Idle | 1 | 104.34 ± 0.00 | 196.0 ± 0.0 | 112.71 ± 0.00 | 39.9% | -1.5997 ± 0.0000 | 0.0 |
| Causal heuristic | 1 | 160.96 ± 0.00 | 287.8 ± 0.0 | 14.97 ± 0.00 | 92.0% | -0.3348 ± 0.0000 | 153.8 |
| Self-consumption (real-time ref.) | 1 | 93.50 ± 0.00 | 163.8 ± 0.0 | 100.59 ± 0.00 | 46.4% | -1.4349 ± 0.0000 | 84.4 |

## 6. XAI and demo

Per-feature context-matched substitution importance, nearest
counterfactuals, and worked explanations of actual decisions:
`xai_per_feature_importance.csv`, `xai_counterfactuals.csv`,
`xai_worked_examples.json`, `figures_xai_per_feature.png`. Interactive
dashboard: `Phase3_Demo_Dashboard.html` (controller/scenario switching,
hour scrubber, SOC/flow chart, per-decision explanation).

## 7. Limitations that remain

- Outages are synthetic; random timing/duration reduces schedule
  memorization but cannot replace real outage data.
- Three households in one German region and period; no other climate,
  tariff regime, or hardware was tested.
- Five seeds improve, but do not eliminate, seed uncertainty.
- Battery actions remain five discrete levels; no forecasting model.
- Reward weights remain design choices; ablations quantify sensitivity.
- Simulation results do not establish safety or optimality on hardware.
