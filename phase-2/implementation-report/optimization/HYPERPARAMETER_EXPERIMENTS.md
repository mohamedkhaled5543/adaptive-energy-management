# Controlled optimization plan · approval gate

The full experiment budget was approved after the frozen-checkpoint diagnostics. PyTorch CPU execution is available and Optuna is absent, so the experiment uses a fixed, staged search with explicit matched controls and makes no package installation a prerequisite.

## Budget

| Stage | Runs | Maximum transitions per run | Maximum transitions |
| --- | ---: | ---: | ---: |
| Independent screens | 8 configurations × 2 algorithms × 2 seeds | 8,192 | 262,144 |
| Promotion and domain-randomization ablation | 3 configurations × 2 algorithms × 3 seeds | 32,768 | 589,824 |
| Fresh-seed confirmation | 2 configurations × 2 algorithms × 8 seeds | 65,536 | 2,097,152 |
| **Training ceiling** | **82 runs** | | **2,949,120** |

The prior concurrent CPU sweep completed 786,432 transitions in roughly 6.5 minutes. Linear extrapolation is about 24–25 minutes, with a planning range of **30–45 minutes** for training, validation, repeated evaluation, and subprocess overhead. Run up to six one-thread CPU workers on the available host. Preserve each trial's config, seed, metrics, best checkpoint, and status in a unique subdirectory. Early stopping can reduce actual steps. If I/O or process contention changes runtime, report observed throughput.

## Screening configurations

All variants start from the frozen agent-control configuration. A grouped intervention is labeled as such. The old checkpoint weights are not substituted for a training control.

| MAPPO screen | Change | Hypothesis |
| --- | --- | --- |
| Control | Existing settings | Refit comparison under identical dates and budget |
| Entropy | 0.03 → 0.01 | Near-uniform entropy may keep the greedy action ranking weak |
| Learning rate | 0.0001 → 0.0003 | The current 64 rollout updates may adapt too slowly |
| PPO clip | 0.20 → 0.10 | Smaller policy changes may stabilize later checkpoints |
| GAE | λ 0.95 → 0.90 | Less credit horizon may reduce variance from outage losses |
| Update cadence, grouped | rollout 2,048 → 1,024; batch 128 → 64; epochs 4 → 2 | Fresher updates with fewer replay passes |
| Capacity | Hidden width 64 → 96 | Test whether the representational width limits the critic or policies |
| Gradient cap | 0.50 → 0.25 | Test whether smaller bounded updates improve stability; log actor and critic norms before attribution |

| Double DQN screen | Change | Hypothesis |
| --- | --- | --- |
| Control | Existing settings | Refit comparison under identical dates and budget |
| Learning rate | 0.0003 → 0.00015 | Lower Q drift and target-chasing variance |
| Replay capacity | 50,000 → 4,096 | Replacement occurs within the screen, testing whether newer transitions adapt faster at the cost of diversity |
| Warm-up | 512 → 2,048 | Increase initial transition diversity before Q updates |
| Target synchronization | 512 → 1,024 steps | Reduce frequent target movement |
| Exploration schedule, grouped | 0.8 → 0.5 decay fraction; ε floor 0.05 → 0.10 | Shift toward the policy earlier while sustaining minority actions later |
| Batch size | 128 → 256 | Improve estimate stability for rare outage transitions |
| Capacity | Hidden width 64 → 96 | Test capacity for rare states without changing depth |

The screen uses the same two seeds, 17 and 29, and a locked development panel. Log MAPPO approximate KL, clip fraction, actor/critic norms, entropy and critic error. Log DQN replay coverage by grid state, TD error and Q scale, and the epsilon schedule. Both record requested versus applied actions. The short screen is a triage mechanism. It cannot rule out the benefits of long warm-up or delayed learning.

## Promotion, regularization and final confirmation

1. Promote the best screening variant per algorithm alongside the original hyperparameters and the same promoted variant with domain randomization. This three-arm comparison estimates the effect of augmentation separately from the chosen hyperparameter profile. Promotion uses seeds 17, 29 and 43.
2. Keep the operating reward and physical constraints fixed. Draw train-only episode-level SOC, capacity, PV, demand and outage controls from the ranges in the generalization plan. Use a separate RNG stream so changing the domain profile does not change seed-controlled episode dates.
3. Select checkpoints on a fixed validation panel containing connected operation, the standard evening outage and development-only stress. Use the equally weighted mean of reward per hour only among candidates that meet the reliability guard. Promotion can stop after 16,384 steps when three successive validations produce no improvement of at least 0.005 reward/hour. In confirmation, start patience after 32,768 steps. Report actual transition counts and the common-budget checkpoint as a sensitivity check.
4. Lock the finalists without opening reserved conditions. Confirm one finalist and its original-hyperparameter control on each of eight new paired training seeds, 101, 113, 127, 139, 151, 163, 179 and 191. All seed/control comparisons use the same dates, validation conditions, test scenarios and starting states. Historical checkpoints and idle form additional scenario-matched comparisons; their three historical seed runs are not paired with the fresh eight seeds.
5. Compare final paired shared reward and operational KPIs including bill plus modeled wear, imported CO₂, unmet load, served fraction, PV autarky, and battery utilization. Require higher mean validation score, a positive paired reward improvement under the reserved stress and a one-sided exact paired sign-flip p-value below 0.025 per algorithm, conditional on exchangeability. Also require no higher pooled outage unmet energy and no seed worsening outage served fraction by more than one percentage point against its matched control. Report mean, sample SD, individual paired contrasts and confidence intervals. Claim no improvement if the reliability guard or evidence threshold is missed, and retain the existing model.

The paired inference describes variation across independent training seeds for a fixed household and simulator. It does not estimate population-wide savings.

[Preregistered search configuration](../../../configs/person2/advanced_optimization_search.yaml) · [Partition and stress design](GENERALIZATION_REPORT.md) · [Baseline diagnosis](BASELINE_DIAGNOSIS.md)

## Screening results

All 32 screening runs completed, using 262,144 transitions. The following are exploratory results on two matched development seeds.

| Algorithm | Variant advanced to promotion | Mean reward/hour difference vs. matched control | Mean outage unmet demand difference | Worst served-fraction difference across the two seeds |
| --- | --- | ---: | ---: | ---: |
| MAPPO | Learning rate 0.0001 → 0.0003 | +0.20536 | −26.40 kWh | −0.04 percentage points |
| Independent Double DQN | Hidden width 64 → 96 | +0.29449 | −36.86 kWh | +9.30 percentage points |

The larger Double DQN batch showed a positive mean reward difference of +0.07451, but one seed lost 12.47 percentage points of outage coverage, so it failed the guard. The tighter MAPPO ratio clip matched the control's measured validation outcome on these runs. The shorter MAPPO update cadence and the slower Double DQN target copies lowered mean validation reward at this budget. These screens do not establish future improvement or deployment recommendations.

[All screening results](../../../artifacts/person2/advanced_optimization/run_2026-12-14/screening/validation_ranking.csv)

## Promotion and augmentation ablation

All 18 promotion runs completed, using 589,824 transitions. Differences below compare against the refit control of the same algorithm and seed.

| Algorithm | Development variant | Mean reward/hour change | Mean outage unmet change, kWh | Worst seed outage served change | Reliability guard |
| --- | --- | ---: | ---: | ---: | --- |
| MAPPO | Higher learning rate only | +0.04395 | −1.16 | −17.18 pp | Fail |
| MAPPO | Higher learning rate + domain randomization | −0.16043 | +25.31 | −44.29 pp | Fail |
| Double DQN | Wider network only | +0.31696 | −39.43 | +7.30 pp | Pass |
| Double DQN | Wider network + domain randomization | −0.00005 | −0.17 | −14.99 pp | Fail |

Both nominal variants entered fresh-seed confirmation as the better measured variants in their respective promotions. The MAPPO challenger already failed the development approval gate and cannot be adopted under the preregistered rules. Confirmation measures the size and repeatability of that failure and gives the comparable policy results. Domain randomization did not improve reliability consistently at the tested budget, so neither randomized policy entered the reserved panel.

[All promotion results](../../../artifacts/person2/advanced_optimization/run_2026-12-14/promotion/validation_ranking.csv)

## Reproduction

From the repository root, use the CPU virtual environment and a fresh output path for every complete sweep:

```powershell
$AemPy = ".\.venv\Scripts\python.exe"
$AemRun = "artifacts/person2/advanced_optimization/reproduction"
foreach ($stage in @("screening", "promotion", "confirmation")) {
    & $AemPy -W error scripts/person2/run_advanced_optimization.py --stage $stage --jobs 6 --output $AemRun
    if ($LASTEXITCODE -ne 0) { throw "Optimization stopped during $stage" }
}
& $AemPy -W error scripts/person2/evaluate_advanced_optimization.py --output $AemRun
& $AemPy -m pytest -q -ra -W error
git diff --check
```

The runner hashes the preregistered plan, simulator configuration and processed dataset files. Each trial stores the effective config, date partition, seed, best and common-budget checkpoints, validation series, losses and applied-action telemetry. The evaluator freezes a checkpoint roster with SHA-256 digests before applying the reserved condition generator.
