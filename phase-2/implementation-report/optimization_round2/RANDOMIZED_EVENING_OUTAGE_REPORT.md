# Randomized Evening Outage Start Time

**Both selected model sets are retained.** Both randomized-evening challengers passed validation. On the unchanged reserved stress panel, Double DQN reduced mean unmet demand by 5.21 kWh against its fixed-time refit, while MAPPO changed outage performance by less than 0.01 kWh. Both fell short of the retained models and the existing promotion standard. The experiment used exactly 262,144 training transitions and took 9 minutes 8 seconds with four training workers, including validation and reserved evaluation.

## Design and budget

The control starts every training outage at 17:00 local time. The challenger draws one start hour uniformly from 16:00, 17:00 and 18:00 per outage episode, then uses that hour on each scheduled outage day within the episode. The window is symmetric around the control, remains in the evening and keeps each four-hour outage within the local day. Both arms use the same seed, dates, episode length, outage occurrence draws, 25% outage episode probability, four-hour duration, daily cadence in outage episodes, opening SOC of 50%, nominal battery capacity, and unscaled load and PV. The sampler uses a separate RNG stream for timing. The baseline and challenger for each algorithm share the same model, optimizer, observations, reward and transition budget.

| Allocation | Matched seeds | Steps per seed | Transitions |
| --- | --- | ---: | ---: |
| MAPPO, control | 197, 211, 223, 227 | 16,384 | 65,536 |
| MAPPO, randomized evening | 197, 211, 223, 227 | 16,384 | 65,536 |
| Double DQN, control | 197, 211, 223, 227 | 16,384 | 65,536 |
| Double DQN, randomized evening | 197, 211, 223, 227 | 16,384 | 65,536 |
| **Total** | **16 trials** | | **262,144** |

The four seeds are fresh relative to the retained training and prior search. “Matched control” means a retrain with the retained hyperparameters and the fixed 17:00 schedule under the same budget, dates and seed as its challenger. The retained snapshots are separately protected. The experiment uses one checkpoint at the common 16,384-transition budget. Test fixtures and greedy evaluation rollouts are separate from the experimental training allocation. There is no additional challenger or control training stage.

## Evaluation and gates

The unchanged validation panel has three conditions over 34 first-half-2017 dates. Connected, the fixed evening outage, and compounded development stress receive equal weight in the checkpoint reward/hour. Energy KPIs pool physical flows over the same panel. Outage coverage pools served outage demand and total outage demand. Reported operating cost is net import expense minus export revenue. Emissions count imported electricity and battery fade measures lost usable capacity. The unit of replication is the training seed. The paired results are randomized evening minus fixed evening on identical greedy validation episodes.

The existing validation criteria require a mean reward/hour gain of at least 0.005, no mean increase in outage unmet demand, at most a one-percentage-point coverage loss for the worst seed, at most 5% mean battery fade increase, and valid physical dispatch. A validation pass allows the unchanged reserved panel to be opened for that algorithm after freezing its roster. The existing reserved criteria require an exact one-sided paired sign-flip p-value below 0.025, the reliability and wear checks, and competitive reward and unmet load against the retained policies. The prior promotion protocol requires eight paired confirmation seeds. With four pairs, the smallest attainable exact p-value is 0.0625. This budget can establish a screening result and cannot establish statistical promotion under the existing protocol. The runner does not change production checkpoints.

## Validation results

All 16 trials finished at 16,384 transitions, using exactly 262,144 experimental training transitions. The exposure audit confirmed both arms used the same sequence of episode dates, lengths and outage occurrence. In seed order 197, 211, 223 and 227, both arms had 792, 884, 832 and 668 outage hours per algorithm. The randomized arm drew 70 starts at 16:00, 80 at 17:00 and 74 at 18:00 per algorithm. The original control drew 224 starts at 17:00. All 16 checkpoint replays passed physical accounting and battery/grid constraints over 39,120 simulated hours. The largest validation physical residual was 1.33 × 10⁻¹⁵ kWh. The full warnings-as-errors regression suite passed 111 tests.

| Algorithm and arm | Reward/hour | Outage coverage | Unmet demand (kWh) | Battery fade (kWh) | Net operating cost (€) | Imported CO₂ (kg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MAPPO, fixed | −1.86150 | 12.75% | 209.40 | 0.007122 | 256.64 | 605.49 |
| MAPPO, randomized | −1.85454 | 12.75% | 209.40 | 0.007122 | 239.29 | 605.76 |
| Double DQN, fixed | −1.43678 | 31.81% | 163.67 | 0.011023 | 133.58 | 598.10 |
| Double DQN, randomized | −1.42088 | 32.77% | 161.34 | 0.011031 | 138.75 | 600.99 |

All reported unmet demand occurred during outages. Arm values are four-seed means. The paired CSV includes full precision, sample SDs and 95% paired t intervals. The intervals are descriptive given four seeds.

| Algorithm | Paired reward/hour change, mean ± SD | 95% CI | Reward wins, ties, losses | Outage unmet change | Worst coverage change | Relative fade change |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MAPPO | +0.00696 ± 0.01396 | [−0.01526, +0.02917] | 1, 2, 1 | 0.00 kWh | 0.00 pp | 0.00% |
| Double DQN | +0.01590 ± 0.02527 | [−0.02432, +0.05612] | 3, 0, 1 | −2.32 kWh | −0.92 pp | +0.08% |

- **MAPPO** passed the validation thresholds. Seed 211 contributed the only reward gain (+0.02790/hour) and the entire mean cost reduction. The policy served the same outage demand on every matched seed. The reward change by condition was +0.00814/hour connected, +0.00776/hour at the fixed evening outage, and +0.00497/hour under compounded development stress.
- **Double DQN** passed the validation thresholds. The mean improvement came from compounded development stress (+0.06168 reward/hour and −2.66 kWh unmet). On the standard evening outage the challenger lost 0.01072 reward/hour and left 0.34 kWh more unmet, averaged across seeds. Operating cost rose on all four seeds. Seed 211 lost 0.92 percentage points of outage coverage over the combined validation panel, within the one-point gate.

[Absolute validation KPIs and runtime](../../../artifacts/person2/optimization_round2/randomized_evening_outage_2026-12-14/results.csv) · [Paired seed statistics](../../../artifacts/person2/optimization_round2/randomized_evening_outage_2026-12-14/paired_seed_statistics.csv) · [Individual pairs](../../../artifacts/person2/optimization_round2/randomized_evening_outage_2026-12-14/paired_screening_differences.csv) · [Condition-level differences](../../../artifacts/person2/optimization_round2/randomized_evening_outage_2026-12-14/paired_validation_condition_differences.csv) · [Matched training exposure](../../../artifacts/person2/optimization_round2/randomized_evening_outage_2026-12-14/matched_training_exposure.csv) · [Performance plot](../../../artifacts/person2/optimization_round2/randomized_evening_outage_2026-12-14/screening_comparison.png)

## Reserved stress results and promotion

The reserved scenario manifest has the same SHA256 as the historical one. The evaluation covered 44,418 simulated hours across both algorithms, including the connected case, both stress cases, the four matched pairs per algorithm, and the retained checkpoints at seeds 17, 29 and 43. The largest residual was 4.64 × 10⁻¹⁵ kWh. The stress table pools the low- and high-opening-SOC cases per policy, then averages across seeds. The paired contrasts use the four matched refits. Comparison with the retained checkpoints uses their three original seeds.

| Algorithm and arm | Reward/hour | Outage coverage | Unmet demand (kWh) | Battery fade (kWh) | Net operating cost (€) | Imported CO₂ (kg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| MAPPO, fixed | −1.95903 | 50.54% | 129.04 | 0.002862 | 26.53 | 124.84 |
| MAPPO, randomized | −1.95815 | 50.54% | 129.05 | 0.002862 | 25.33 | 124.84 |
| MAPPO, retained | −1.48747 | 62.11% | 98.86 | 0.008117 | −8.10 | 134.19 |
| Double DQN, fixed | −1.45740 | 62.77% | 97.15 | 0.004152 | −9.33 | 128.58 |
| Double DQN, randomized | −1.38155 | 64.76% | 91.94 | 0.003928 | −7.60 | 132.39 |
| Double DQN, retained | −0.66064 | 83.87% | 42.08 | 0.008189 | 9.99 | 147.88 |

| Challenger | Paired reward/hour change | 95% CI | Exact one-sided p | Reliability | Wear | Competitive with retained | Promote |
| --- | ---: | ---: | ---: | --- | --- | --- | --- |
| MAPPO | +0.00087 | [−0.00199, +0.00373] | 0.500 | Fail | Pass | Fail | No |
| Double DQN | +0.07585 | [−0.01809, +0.16980] | 0.125 | Pass | Pass | Fail | No |

MAPPO increased average reserved unmet demand by 0.00135 kWh, driven by seed 227. This barely changes physical supply but exceeds the registered zero-increase gate. Its challenger still left 30.19 kWh more unmet demand than the retained set. Double DQN reduced unmet demand on all four reserved pairs, by 5.21 kWh on average, and raised coverage by 2.00 percentage points. Its challenger still left 49.86 kWh more unmet than the retained set. Both missed the paired reward threshold and confirmation seed count. The paired intervals include zero, and the reserved conditions evaluate simulated stress on previously used dates from the same household.

All six original Phase 2 and all six selected checkpoint hashes matched their historical manifests both before and after the run. The two selected policy sets remain under `artifacts/person2/final_optimization/checkpoints/`. All 16 experimental checkpoint digests were verified against the run results.

[Promotion gates](../../../artifacts/person2/optimization_round2/randomized_evening_outage_2026-12-14/promotion_gates.csv) · [MAPPO reserved policy KPIs](../../../artifacts/person2/optimization_round2/randomized_evening_outage_2026-12-14/reserved_kpis_mappo.csv) · [Double DQN reserved policy KPIs](../../../artifacts/person2/optimization_round2/randomized_evening_outage_2026-12-14/reserved_kpis_double_dqn.csv) · [MAPPO reserved pairs](../../../artifacts/person2/optimization_round2/randomized_evening_outage_2026-12-14/reserved_paired_differences_mappo.csv) · [Double DQN reserved pairs](../../../artifacts/person2/optimization_round2/randomized_evening_outage_2026-12-14/reserved_paired_differences_double_dqn.csv) · [Budget and initial hashes](../../../artifacts/person2/optimization_round2/randomized_evening_outage_2026-12-14/manifest.json) · [Completion and final hashes](../../../artifacts/person2/optimization_round2/randomized_evening_outage_2026-12-14/completed.json)

## Reproduction

From the project root, use the installed project environment and choose a new output directory for each reproduction. Each full reproduction independently consumes the entire 262,144-transition allocation.

```powershell
$python = '.venv/Scripts/python.exe'
& $python -W error -m pytest -q
& $python -W error scripts/person2/run_randomized_evening_outage.py --output artifacts/person2/optimization_round2/randomized_evening_outage_repeat1 --jobs 4
```

[Experiment configuration](../../../configs/person2/optimization_round2/randomized_evening_outage.yaml) · [Previous validation gates](../../../configs/person2/optimization_round2/experiment.yaml) · [Previous reserved protocol](../../../configs/person2/advanced_optimization_search.yaml)
