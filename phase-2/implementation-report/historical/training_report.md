# Training report

## Protocol

Training used the 305 valid seasonal training days, split into contiguous chunks of up to seven Berlin calendar days. At reset, each chunk starts at 50% SOC and nominal 13.5 kWh capacity. The sampled episode uses the fixed evening outage schedule with probability 0.25. Each seed used 32,768 simulator transitions, for 196,608 practical training transitions across both algorithms. Each smoke run used 1,024 separate transitions and saved artifacts under `artifacts/person2/smoke/`.

At steps 8,192, 16,384, 24,576 and 32,768, greedy evaluation uses the 100 validation days twice, under normal and synthetic evening outages. The selection score is the arithmetic mean of the two reward-per-hour values. A tie retains the earlier checkpoint. An unfinished training episode is logged with its observed length and excluded from the complete-episode means and moving averages. Test periods enter only the final evaluation.

The [training configuration](../../../configs/person2/rl.yaml) records learning rate, batch size, discount, gradient clipping, MAPPO entropy/clipping/GAE and Double DQN exploration/target schedules. Effective configurations, per-update losses, seed logs and validation CSVs are in [training_logs](../../../artifacts/person2/training_logs).

## Measured runs

| Algorithm | Seed | Transitions | Selected step | Selection score | Runtime, seconds | Checkpoint |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| MAPPO | 17 | 32,768 | 32,768 | -0.06558 | 72.85 | `mappo_seed17.pt` |
| MAPPO | 29 | 32,768 | 24,576 | -0.07127 | 69.72 | `mappo_seed29.pt` |
| MAPPO | 43 | 32,768 | 16,384 | -0.56469 | 71.25 | `mappo_seed43.pt` |
| Double DQN | 17 | 32,768 | 24,576 | -0.21236 | 71.60 | `double_dqn_seed17.pt` |
| Double DQN | 29 | 32,768 | 24,576 | -0.15020 | 69.02 | `double_dqn_seed29.pt` |
| Double DQN | 43 | 32,768 | 32,768 | -0.09185 | 70.04 | `double_dqn_seed43.pt` |

All files listed above are in `artifacts/person2/checkpoints/`. Runtime is elapsed time including validation, measured with one CPU thread per training process while the algorithm sweeps ran concurrently. Smoke training completed in 8.0 s for MAPPO and 2.3 s for Double DQN.

| Learning metric, mean ± sample SD | MAPPO | Double DQN |
| --- | ---: | ---: |
| Complete training episode reward | -22.74 ± 6.57 | -24.03 ± 6.82 |
| Complete training episode hours | 110.40 ± 5.01 | 110.40 ± 5.01 |
| First validation reward/hour | -0.6652 ± 0.1481 | -0.7593 ± 0.0631 |
| Last validation reward/hour | -0.2340 ± 0.2867 | -0.2265 ± 0.1236 |
| Last minus first validation reward/hour | 0.4313 ± 0.3907 | 0.5328 ± 0.1373 |
| Final interval change in validation reward/hour | 0.1274 ± 0.2210 | -0.0279 ± 0.1634 |

Both seed averages improved across the measured steps. Large late-interval changes and the MAPPO spread provide limited evidence for convergence. The two learning curves show ten completed episodes per moving window, with an hourly view to account for varying episode lengths. The stability plot shows validation means and sample standard deviations.

## Reproducibility

The [environment record](../../../artifacts/person2/training_logs/environment.txt) lists installed versions. PyTorch 2.12.1+cpu and Gymnasium 1.3.0 were installed in the existing CPython 3.13.14 environment. PyPDF 7.3.1 was installed to read the rubric. Pip reported `No broken requirements found.` CPU is the tested path. A CUDA run requires a compatible CUDA build of PyTorch and hardware, and was outside the measured runs.
