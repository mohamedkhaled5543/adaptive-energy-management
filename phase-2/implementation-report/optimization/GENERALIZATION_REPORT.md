# Generalization evidence and reserved evaluation design

## Inexpensive validation-only probe

The six frozen checkpoints and idle replayed the same two 2017 seasonal validation blocks with four condition profiles. Each controller-profile row covers 336 hours, for 9,408 total simulated hours. The output preserves the block starts, scenario settings and input fingerprints. No weight update was performed.

| Development condition | Idle unmet outage kWh | MAPPO mean unmet outage kWh | Double DQN mean unmet outage kWh |
| --- | ---: | ---: | ---: |
| Connected | 0.00 | 0.00 | 0.00 |
| Evening, 17:00 start and four hours | 44.81 | 42.11 | 4.49 |
| Midday, 12:00 start and three hours | 30.00 | 29.99 | 8.92 |
| Late, 21:00 start and five hours, 35% opening SOC, 85% capacity, lower PV and higher demand | 56.90 | 48.99 | 9.88 |

Double DQN's mean outage served fraction dropped from 91.23% in the evening probe to 82.94% at midday and 82.64% in the late combined probe. Late-probe unmet demand ranged from 3.33 to 19.06 kWh across its seeds. MAPPO was near idle at midday. In the connected probe, the mean net bills were €25.31 for MAPPO, €30.74 for Double DQN and €28.57 for idle. The different availability profiles also change the underlying demand during an outage, so the direction of unmet kWh alone does not identify the effect of start time separately from event load.

These are diagnostics on known validation dates, under explicit development variations. They are not final generalization results.

## Proposed separated development and reserved-condition panel

| Set | Calendar and historical eligibility | Days |
| --- | --- | ---: |
| Training | 2016, original seasonal train only | 112 |
| Tuning/early stopping | January–June 2017, original seasonal validation only | 34 |
| Reserved-condition evaluation | July–October 2017, original seasonal test days after the cutoff | 28 |

The held-out dates were used in earlier published benchmarks, so even this later calendar window cannot be claimed as an untouched observational final set. New claims will be limited to a preregistered synthetic condition panel whose schedules and compounded settings are withheld from tuning. An untouched observational replication needs a new household or measurement period. The already inspected 12-scenario benchmark remains historical evidence.

| Factor | Domain-randomized training range | Reserved challenge design |
| --- | --- | --- |
| Opening SOC | 25–80% | 12–20% or 85–93% |
| Initial usable capacity | 80–100% nominal | 72–79% nominal in the low-capacity stress |
| PV and demand | PV 0.8–1.2×, demand 0.9–1.2× | Joint PV 0.55–0.70× and demand 1.25–1.40× |
| Outages | Random start, 1–5 h durations, training-only seed | Separate fixed seed, mixed starts and 6–8 h durations |
| Normal connected comparator | Observed PV/load and intact grid | Same reserved dates with intact grid |

The mode and physical topology remain identical across algorithms. The environment exposes current grid availability while keeping future outage schedules hidden. Chronological restrictions apply to both episode sampling and lag-feature boundaries. Each comparison reuses the same precomputed calendar, sampled parameters, and outage masks for every policy, with physics and provenance audited separately.

## Training augmentation outcome

The training-only ablation varied opening SOC, usable capacity, load and PV scales, and outage start/duration at the episode level. The date sequence and outage occurrence draws used separate RNG streams and matched the unaugmented variant for each seed. The MAPPO augmented variant increased mean development unmet demand by 25.31 kWh against its matched control. Double DQN augmentation reduced mean unmet demand by 0.17 kWh, but one seed lost 14.99 percentage points of outage served fraction. Both failed the reliability guard. The nominal variants are the reserved-panel challengers. This ablation does not isolate one specific source of randomization or rule out a narrower curriculum.

## Results after opening the reserved conditions

The frozen roster was evaluated on both reserved compounded stresses without further policy updates. Low and high opening SOC use independently drawn block-specific durations, timings, demand, PV, and capacity within the preregistered ranges. Their different outage loads mean comparing the two rows does not isolate the effect of SOC.

| Reserved stress | Idle unmet kWh | Archived MAPPO | MAPPO challenger | Archived Double DQN | Double DQN challenger |
| --- | ---: | ---: | ---: | ---: | ---: |
| Low opening SOC | 67.94 | 49.49 | 43.33 | 21.60 | 44.63 |
| High opening SOC | 75.56 | 49.37 | 42.03 | 20.48 | 38.21 |

The higher-rate MAPPO reduced mean unmet demand in both cases relative to the archive, but the matched training controls exposed a large reliability regression on one seed. The wider Double DQN performed worse than the archive in both stress conditions. The audit verified 78,741 simulator-hours across 39 controller runs. The results apply to the locked synthetic cases and these dates. They do not establish performance on a new household or naturally observed outage.

[Frozen roster](../../../artifacts/person2/advanced_optimization/run_2026-12-14/reserved_evaluation/frozen_roster.json) · [Reserved scenario parameters](../../../artifacts/person2/advanced_optimization/run_2026-12-14/reserved_evaluation/scenario_manifest.json) · [Full comparison and gates](FINAL_MODEL_COMPARISON.md)

[Validation probe CSV](../../../artifacts/person2/advanced_optimization/diagnostic_2026-12-14/validation_probe.csv) · [Recorded date and probe manifest](../../../artifacts/person2/advanced_optimization/diagnostic_2026-12-14/diagnostic_protocol.json)
