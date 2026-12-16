# Phase 2 final reinforcement learning optimization

Adaptive Energy Management for Renewable Energy Systems · Engineering report · 13 December 2026

## Architecture and outage correction

The household PV, battery, and grid simulator is wrapped by one cooperative Gymnasium environment. The Battery Agent observes SOC, power limits, recent causal signals and time, and selects one of five signed battery power levels. The Grid Agent observes its own public signals and selects one of eight PV curtailment, grid charging, and export permission settings. The environment combines them into one control action and returns a shared reward. No actor receives realized future values or oracle fields.

```mermaid
flowchart LR
    S["Causal state and known grid availability"] --> B["Battery Agent: five feasible setpoints"]
    S --> G["Grid Agent: eight permission combinations"]
    B --> J["Joint action"]
    G --> J
    J --> C["Islanded or grid-connected simulator dispatch"]
    C --> P["AC balance and battery energy provenance"]
    C --> R["Shared reward and next causal state"]
```

The previous automatic backup logic replaced any selected battery action while the grid was unavailable. This removed the direct causal relationship between battery action and immediate outage dispatch. The new `agent` mode passes the battery action to the physics in both states. In an outage, the grid import and export limits remain zero, solar can serve load before charging, feasible discharge serves only the remaining local deficit, and SOC, retirement and battery power limits still apply. The legacy system configuration and automatic-backup mode remain available. Agent-mode idle is the primary non-learning comparator. The automatic backup rule is evaluated separately under the same profiles and physical parameters to show the impact of switching dispatch authority.

[Simulator](../../src/aem/simulator.py) · [Environment](../../src/aem/rl/environment.py) · [Regression tests](../../tests/person2/test_outage_control.py)

## Policies and training

MAPPO uses two two-hidden-layer categorical actors for local battery and grid observations, and a centralized value network using the 19-feature causal view. The battery has an 18-feature view and five action logits. The grid has a 15-feature view and eight action logits. GAE, actor-ratio clipping, shared rewards, minibatching and gradient clipping are preserved.

Independent Double DQN uses a separate online and frozen target network pair per agent, with independent Q predictions and optimizers. The online network chooses the next action and the target network scores it. Replay batches use the same transitions and team reward. The original network widths, discount, learning rate, synchronization, exploration settings and replay capacity are preserved.

| Setting | MAPPO | Independent Double DQN |
| --- | ---: | ---: |
| Transitions per seed | 131,072 | 131,072 |
| CPU seeds | 17, 29, 43 | 17, 29, 43 |
| Hidden width | 64 | 64 |
| Learning rate | 0.0001 | 0.0003 |
| Entropy regularization | 0.03 | — |
| Rollout length | Up to 2,048 | — |
| PPO clip and GAE λ | 0.2 and 0.95 | — |
| Batch size and discount | 128 and 0.99 | 128 and 0.99 |
| Replay, warm-up and target update | — | 50,000, 512 and every 512 transitions |
| Exploration | Categorical sampling | ε = 1.0 to 0.05 over 80% of the step budget |
| Validation frequency | Every 16,384 steps | Every 16,384 steps |

The training days, 25% evening-outage episode augmentation, test days and simulator assumptions are shared. Each seed selects the snapshot with the highest average of normal and outage validation reward per hour. Algorithm selection for this objective uses the mean of the three seed-specific validation selection scores. Held-out scores characterize the selected policies. The optimized experiment changes MAPPO's learning rate, entropy and rollout size together, and runs both algorithms for a longer budget under the new authority. This is a paired protocol comparison, not an isolated hyperparameter ablation.

[MAPPO source](../../src/aem/rl/algorithms/mappo.py) · [Double DQN source](../../src/aem/rl/algorithms/double_dqn.py) · [Final configuration](../../configs/person2/final_optimization.yaml)

## Reward and battery accounting

The cooperative objective retains six terms: operating cost, import emissions, unmet demand, degradation, voluntary PV curtailment, and infeasibility. A separate terminal settlement values the difference between terminal and initial deliverable AC inventory at €0.12/kWh. The settlement is applied once and does not change the bill or physical energy balance. Capacity-loss-value wear in training remains separate from physical fade and terminal value. A scope review found no justification for retuning the weights. For example, a 1 kWh unmet load incurs 20 reward units while battery wear costs approximately €0.093 per AC kWh discharged. Retaining inventory helps future outages and may reduce cycling in the normal base scenario.

The battery ledger preserves PV-origin, grid-origin, and unknown-opening energy. It converts AC charging to stored energy through efficiency, allocates self-discharge and discharge in the same mix, deducts capacity-related energy spill, and attributes discharged energy to load or export. Retirement disables further battery exchange at the configured capacity limit. Audited autarky counts only local PV delivered to load, including PV-origin battery discharge. No artificial renewable credit is granted for grid charging.

[Reward objective](../../configs/person2/reward.yaml) · [Energy provenance](../../src/aem/models/provenance.py) · [Reward and engineering limitations](PHASE2_LIMITATIONS.md)

## Experiments and completion evidence

Both learners completed smoke and full CPU training. The following evidence supports the comparison and deployment analysis.

- [Numerical results, baseline and historical-policy comparisons](PHASE2_RESULTS.md)
- [MAPPO learning curve](../../artifacts/person2/final_optimization/figures/mappo_learning_curve.png) and [Double DQN learning curve](../../artifacts/person2/final_optimization/figures/double_dqn_learning_curve.png)
- [Validation stability](../../artifacts/person2/final_optimization/figures/training_stability.png) and [selected versus applied actions](../../artifacts/person2/final_optimization/figures/action_distributions.png)
- [Independent physical audit](../../artifacts/person2/final_optimization/evaluation/physical_dispatch_audit.json) and [complete scenario benchmark](../../artifacts/person2/final_optimization/evaluation/benchmark_report.md)
- [Exact PowerShell commands](PHASE2_REPRODUCIBILITY.md) and [scope and known limitations](PHASE2_LIMITATIONS.md)

The 12 valid seasonal variants each use 2,377 held-out hours. They cover the standard connected scenario, three outage starting SOCs, aged storage, high demand, low and high PV, flat and spot-export tariffs, a battery reserve, and price volatility. The historical automatic-backup policies are also replayed with agent authority so that comparison of policies uses identical test dispatch rules. The chronology-based variant is excluded because it intersects the seasonal training or validation set.

## Numerical results and algorithm selection

| Case and metric | Idle reference | MAPPO | Independent Double DQN |
| --- | ---: | ---: | ---: |
| Base net operating bill, EUR | −64.68 | −88.03 | −46.17 |
| Base imported emissions, kg CO₂ | 417.89 | 373.31 | 412.31 |
| Standard outage unmet demand, kWh | 179.79 | 143.81 | 16.68 |
| Standard outage energy served | 32.42% | 45.94% | 93.73% |

Independent Double DQN was selected for the shared objective at the end of Phase 2 (in Phase 3 the improved MAPPO became the final model; see the Phase 3 final report). Its three-seed validation selection score averaged −0.113 reward per hour versus −0.818 for MAPPO. The held-out data support that selection when outage reliability is emphasized. MAPPO achieved the lower base bill and emissions among all three controllers and used less battery throughput than Double DQN in both the base and standard outage scenarios. The preference depends on the objective. Automatic backup was measured separately and left 101.06 kWh unmet during the standard outage. Previous checkpoints replayed under direct control left 179.79 kWh unmet for MAPPO and 131.67 kWh for Double DQN.

## Final verification

- The warning-as-error suite returned **103 passed in 19.16 s** — this is the Phase-2-era test count, recorded at the end of Phase 2; the current suite has since grown to **144 tests** in Phase 3, and 144 is the count that applies to the final submission. Existing tests still pass.
- All six 131,072-step training runs completed, totaling **786,432 transitions**. Independently repeated smoke jobs reproduced the checkpoint tensors, update metrics, validation scores and action logs exactly.
- The **28,524-hour** independent physical audit had a maximum energy-accounting residual of **4.44 × 10⁻¹⁵ kWh**. The evaluation generated 84 controller-scenario totals, with all three seeds included for both learned algorithms.
- An independent replay loaded six new and twelve historical checkpoints and reproduced twelve learned base/outage rows. In the seed-17 demonstration, both policies completed a full 168-hour held-out block, including 28 outage hours. Direct battery setpoints were applied. Double DQN left no unmet demand in this block; MAPPO left 28.86 kWh unmet. The full-split stress results above reflect the broader reliability distribution.

The requested engineering and experimental completion criteria are met. These measurements describe one household and one synthetic outage schedule across three training seeds. [Integration verification](../../artifacts/person2/final_optimization/verification/integration_verification.json)

## Remaining work

At the end of Phase 2 the remaining work was: diagnose and improve MAPPO's weak
outage reliability, increase both algorithms beyond three seeds, test robustness
under varied outage timing/duration and household configurations, strengthen XAI
to per-feature explanations of the final models, and integrate everything into the
final system and demonstration. That work was completed in Phase 3 (see
`reports/phase3/FINAL_REPORT.md` and `reports/phase3/improvement/IMPROVEMENT_REPORT.md`).
Known Phase 2 limitations are documented in [PHASE2_LIMITATIONS.md](PHASE2_LIMITATIONS.md).
