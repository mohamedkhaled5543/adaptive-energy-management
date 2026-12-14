# Adaptive Energy Management for Renewable Energy Systems — Final Report (Phase 3)

**Official project description:** Investigate intelligent energy-storage and allocation
strategies that reduce operational costs and emissions while maintaining reliability
under changing energy conditions.

This report completes the project across all three phases. Phase 1 defined the problem,
objectives and the roles of Reinforcement Learning (RL), Multi-Agent Systems (MAS) and
Explainable AI (XAI). Phase 2 implemented the simulator interface, two cooperative
agents and two RL algorithms with a held-out benchmark. Phase 3 integrates the final
system, adds transparent baselines, paired statistical comparison, convergence and
latency analysis, three XAI methods applied to actual decisions, an interactive
demonstration, and a verified submission package.

Every number below was recomputed or re-verified on 14 December 2026 from the recorded
checkpoints and data in this repository. Nothing is copied from an unverified claim.

## 1. Problem and objectives

A residential prosumer with rooftop solar PV, a battery and a grid connection must decide
every hour how to allocate PV energy, charge or discharge the battery, and interact with
the grid. Decisions trade off four competing objectives: operating cost, imported-electricity
emissions, reliability during grid outages, and battery degradation. A decision that saves
money now can leave the battery empty during a later outage; aggressive cycling improves
service but wears the battery.

The study uses measured hourly PV and household-meter data from the CoSSMic household
DE_KN_residential4 in Konstanz, Germany (2016–2017, Open Power System Data), German
day-ahead prices (Ember/ENTSO-E) with 2017 household tariff components, SMARD
generation-mix carbon-intensity estimates, and a Tesla Powerwall 2 AC battery model
(13.5 kWh usable, 5 kW charge/discharge, 90% round-trip efficiency). After data-quality
filtering, 504 valid days remain, split seasonally into 305 training, 100 validation and
99 test days. Outages are synthetic stress scenarios because the household data contains
no real outage events; outage results are stress-test results, not measured reliability.

## 2. Final system architecture

```mermaid
flowchart LR
    Data[Measured PV, demand, price, carbon signals] --> Sim[Hourly PV-battery-grid simulator]
    Sim -->|Causal observations| Env[Gymnasium multi-agent environment]
    Env -->|18-feature local vector| BA[Battery Agent: 5 setpoints]
    Env -->|15-feature local vector| GA[Grid Agent: 8 permission combinations]
    BA --> Joint[Joint control action]
    GA --> Joint
    Joint --> Sim
    Sim --> Reward[Shared cooperative reward]
    Sim --> Ledger[PV / grid / unknown energy provenance]
    Ledger --> KPIs[Cost, emissions, reliability, wear metrics]
    Env --> XAI[Feature importance + counterfactuals + rule-based explanations]
```

**Battery Agent.** Chooses one of five signed power levels (max/medium discharge, idle,
medium/max charge), scaled by the feasible charge/discharge limit. It acts in both
grid-connected and outage hours.

**Grid Agent.** Chooses one of eight combinations of voluntary PV curtailment
(0% or 25%), grid-charging permission and export permission. During an outage these
permissions are physically disabled and only the Battery Agent can act.

**Interaction.** The two choices are decoded into one joint control action applied to the
same simulator. For example, the Battery Agent may request charging while the Grid Agent
forbids grid charging, in which case charging is limited to local PV surplus. Both agents
receive the same shared reward, so credit assignment is cooperative.

**Observation boundary.** Agents see only causal information: battery state, time,
published prices, grid availability and previous-hour PV/load/carbon signals. Current-hour
actuals are never exposed to learned policies; the environment raises an error if oracle
fields leak into an observation.

**Reward.** A shared penalty combining operating cost (weight 1.0), imported emissions
(0.12 per kg), unmet load (20 per kWh), battery degradation (capacity-loss value,
about EUR 0.093 per discharged kWh), voluntary PV curtailment (0.03 per kWh) and
requested-vs-applied battery infeasibility, plus a terminal settlement valuing the change
in deliverable battery inventory at EUR 0.12/kWh. The terminal term is a reward shaping
device only; it is excluded from the reported operating bill.

**Physical correctness.** The simulator enforces SOC and power limits, forbids simultaneous
charge/discharge, prevents battery export, applies conversion efficiency, models linear
throughput-based capacity fade with an explicit retirement condition, and tracks the origin
(PV, grid, unknown opening inventory) of stored energy so autarky counts only realized
local PV supply. An independent audit of 28,524 simulated hours found a maximum
energy-accounting residual of 4.44e-15 kWh against a 1e-9 kWh tolerance.

## 3. Reinforcement learning algorithms

Both algorithms were trained for 131,072 transitions per seed on three seeds (17, 29, 43),
with training and checkpoint selection confined to the training and validation splits.
Validation selection used the mean reward per hour across connected and synthetic-outage
validation. Training took about 385 s per MAPPO seed and 391 s per Double DQN seed on CPU.

**MAPPO** (Multi-Agent Proximal Policy Optimization): two categorical actors with local
observations and one centralized critic over the 19-feature causal view (centralized
training, decentralized execution). GAE (lambda 0.95), per-actor PPO ratio clipping
(0.2), entropy regularization (0.03), minibatching and gradient clipping. 16,910 parameters.

**Independent Double DQN:** a separate online/target Q-network pair per agent. The online
network selects the next action and the target network evaluates it (the Double DQN
correction), with Huber TD loss, a 50,000-transition shared-reward replay buffer,
epsilon decay from 1.0 to 0.05, and target synchronization every 512 transitions.
22,810 parameters including target networks.

**Convergence.** Validation selection scores improved from first to best check by
+0.64/+0.36/+0.70 reward/hour for Double DQN seeds, but only +0.002/+0.15/0.00 for MAPPO.
MAPPO's validation curve is essentially flat and one seed's best checkpoint is its first
check (step 16,384), which then degrades. Double DQN is the algorithm that demonstrably
learned the shared objective; MAPPO's implementation is correct and tested, but its
learned policy is weak on reliability (Section 5). This is reported honestly rather than
hidden: correct implementation and strong performance are different claims.

![Convergence](../../artifacts/phase3/figures/convergence_validation.png)

**Inference cost.** Greedy joint decisions take 0.084 ms (MAPPO) and 0.082 ms
(Double DQN) per hour-step on CPU — far below the hourly control interval.

## 4. Evaluation methods

Four complementary evaluation methods are implemented (the rubric requires two):

1. **Operational KPI benchmark.** All controllers are rolled out on all 99 held-out test
   days (2,377 hours) across 12 seasonal scenarios: base, synthetic evening outage at
   three initial SOC levels, aged battery, battery reserve, high load, low/high PV,
   flat tariff, spot export and price volatility. KPIs are pooled over summed energy
   before forming ratios: net bill, imported emissions, unmet demand, outage served
   fraction, PV autarky, battery throughput and fade, and shared reward.
2. **Paired statistical comparison.** Double DQN minus MAPPO differences are paired by
   scenario, training seed and episode block (66 pairs per scenario), with percentile
   bootstrap 95% confidence intervals. Blocks come from one household, so intervals
   describe within-benchmark variability, not population generalization.
3. **Convergence and stability analysis.** Validation curves, selected-step analysis,
   seed spread, training runtime and inference latency.
4. **Robustness stress testing.** The scenario suite above, plus automatic-backup and
   baseline references under identical physical conditions.

**Baselines.** Idle (battery unused), automatic backup (rule-based outage discharge),
a new **causal heuristic** (reserve-aware, price-aware rules using only the agents'
causal information), and a **self-consumption reference** that reacts to current-hour
net load like a local inverter. The self-consumption rule is information-advantaged and
is labelled as such; it is not a fair RL comparator, but it is an honest upper reference
for what simple real-time control achieves.

## 5. Results

Mean over three seeds for learned policies; single deterministic run for baselines.
Negative bill = net export credit.

### Base scenario (grid connected, all demand served by every controller)

| Controller | Net bill EUR | Import CO2 kg | Reward/hour | Battery discharge kWh | PV autarky |
| --- | ---: | ---: | ---: | ---: | ---: |
| MAPPO | -88.03 ± 10.69 | 373.31 | 0.0054 | 133.22 | 42.9% |
| Independent Double DQN | -46.17 ± 4.86 | 412.31 | -0.0078 | 176.48 | 45.8% |
| Idle reference | -64.68 | 417.89 | 0.0061 | 0.00 | 42.1% |
| Causal heuristic | -50.88 | 424.18 | -0.0021 | 189.13 | 45.3% |
| Self-consumption (real-time ref.) | -128.26 | 211.94 | 0.0223 | 456.73 | 65.2% |

### Synthetic outage scenario (17:00–21:00 daily, 50% initial SOC)

| Controller | Net bill EUR | Import CO2 kg | Unmet kWh | Outage served | Reward/hour |
| --- | ---: | ---: | ---: | ---: | ---: |
| MAPPO | -101.16 ± 12.17 | 301.97 | 143.81 | 45.9% | -1.1966 |
| Independent Double DQN | -31.32 ± 4.86 | 378.74 | 16.68 | 93.7% | -0.1610 |
| Idle reference | -85.68 | 334.70 | 179.79 | 32.4% | -1.4936 |
| Causal heuristic | -35.24 | 394.02 | 52.78 | 80.2% | -0.4533 |
| Self-consumption (real-time ref.) | -114.81 | 179.08 | 64.41 | 75.8% | -0.5236 |
| Automatic backup reference | — | — | 101.06 | 62.0% | — |

![Base comparison](../../artifacts/phase3/figures/final_comparison_base_test.png)
![Outage comparison](../../artifacts/phase3/figures/final_comparison_outage_stress_test.png)

### Interpretation

- **Double DQN is selected for the shared objective.** Its mean validation selection
  score (-0.113 reward/hour) far exceeds MAPPO's (-0.818), and on held-out outages it
  serves 93.7% of demand versus MAPPO's 45.9% and idle's 32.4%. The paired per-block
  analysis confirms this is systematic: Double DQN leaves less unmet demand in every
  paired block where either policy leaves any (mean difference -5.78 kWh per block,
  bootstrap 95% CI [-8.29, -3.56]).
- **MAPPO is better on connected economics.** On base days MAPPO has the lowest bill
  and emissions among information-matched controllers, cycling the battery least.
  Paired differences show Double DQN costs EUR 1.90 more per block (CI [1.50, 2.30])
  and emits 1.77 kg more CO2 (CI [0.77, 2.73]) on base days. The algorithms occupy
  different points on the cost–reliability trade-off; neither dominates.
- **The causal heuristic is a strong baseline.** It beats MAPPO decisively on outage
  reliability (80.2% served) and approaches Double DQN's economics, showing that
  part of the learned advantage is achievable with transparent rules. Double DQN still
  serves 13.5 percentage points more outage demand than the heuristic.
- **The real-time self-consumption reference exposes under-cycling.** With current-hour
  information it cycles 456.73 kWh (about 3x the learned policies) and achieves far
  lower bill and emissions on connected days, but worse outage reliability than
  Double DQN because it does not preserve reserve. Learned causal policies are
  conservative: coarse 5-level actions, degradation and terminal-inventory penalties,
  and no current-hour PV/load knowledge all discourage cycling. This gap is a genuine
  finding and the clearest direction for future work.
- **Robustness.** Across all 12 scenarios, connected variants serve 100% of demand for
  every controller. In outage variants at 20%/50%/80% initial SOC, Double DQN unmet
  demand is 17.0/16.7/16.7 kWh versus MAPPO's 154.9/143.8/132.5 kWh and idle's
  179.8 kWh, so the reliability ordering is stable, not an artefact of one initial SOC.

## 6. Explainable AI

Three XAI methods explain actual greedy decisions from the trained policies on held-out
trajectories (the rubric requires two):

1. **Feature-group importance (context-matched substitution).** One input group
   (battery state, tariff, previous-hour signals) is replaced with values from an
   observed donor state with the same hour and grid availability, and the action-flip
   rate and score-margin change are measured. Double DQN decisions are most sensitive
   to previous-hour signals and battery state (flip rates 18–33%); MAPPO grid decisions
   are nearly insensitive (below 2%), consistent with its weak learning signal.
2. **Counterfactual explanations.** For sampled decisions, the closest observed
   substitution that flips the greedy action is recorded with full before/after
   observations, action labels and margins: 133 examples (96 Double DQN, 37 MAPPO).
   Example: a small previous-hour substitution (normalized distance 0.011) flips
   Double DQN from maximum to medium discharge, showing locally smooth decision
   boundaries rather than brittle ones.
3. **Rule-based explanations.** Each demonstrated joint decision is explained in plain
   language from causal conditions (SOC, prices, previous-hour balance, grid status),
   with the model's score margin. Reasons are stated as conditions *consistent with*
   the decision, not proof of internal cause. Eighteen worked examples from the
   demonstration week are in `artifacts/phase3/xai/rule_based_examples.json`.

![XAI feature importance](../../artifacts/phase3/figures/xai_feature_importance.png)

Together the methods improve trust in different ways: importance shows *what the policy
listens to*, counterfactuals show *what would have to change* for a different decision,
and rule-based accounts make *individual decisions* auditable by a human operator.
Limitations: substituted observations are hybrid states that may not lie on a reachable
trajectory; margins are in incomparable units across algorithms (logits vs Q-values);
action categories a policy never selects have no explanatory support.

## 7. Demonstration

- Interactive dashboard: `artifacts/phase3/demo/index.html` (self-contained, no server):
  headline results, 168-hour outage-week SOC traces for MAPPO, Double DQN and the causal
  heuristic, and rule-based explanations of actual decisions. In that week Double DQN
  leaves 0.00 kWh unmet, the heuristic 6.94 kWh and MAPPO 28.86 kWh.
- Command-line demo: `scripts/person2/run_demo.py --checkpoint <checkpoint>` prints
  hourly joint actions, applied battery power, SOC, flows, cost, emissions and reward.
- Full pipeline: `scripts/phase3/run_final.py` regenerates every Phase 3 table, figure,
  explanation and the dashboard from the verified checkpoints in about 36 seconds.

## 8. Verification

- **142 automated tests pass** with warnings as errors (`pytest -q -ra -W error`),
  covering battery physics, data integrity, simulator balance, causal observation
  masking, joint-action interaction, MAPPO/Double DQN update correctness, evaluation
  accounting, outage control, baselines, explanations, statistics and reproducibility.
- All six checkpoints hash-match their manifest and their recorded input fingerprints.
- Smoke training of both algorithms (1,024 transitions) completes and reloads.
- The Phase 2 benchmark was regenerated end-to-end from the handoff checkpoints and
  reproduced the recorded headline numbers exactly.
- A cross-platform reproducibility bug was found and fixed: input fingerprints hashed
  raw file bytes, so checkpoints trained on a Windows CRLF checkout failed verification
  on Linux. Fingerprints now canonicalize line endings, legacy CRLF hashes still
  verify, and config files are pinned to LF in `.gitattributes`.

## 9. Limitations

One household, one seasonal split, three training seeds. Outages are synthetic with a
fixed evening schedule also used in training augmentation; random outage timing/duration
and other households are untested. The battery model uses fixed efficiency and a linear
warranty-based fade approximation. Actions are coarse (5 battery levels), observations
exclude forecasts, and the reward weights are design choices, not measured preferences.
MAPPO underperforms on reliability despite a correct implementation. Results are
simulation evidence and do not establish safety or optimality on physical hardware.

## 10. Conclusion

The final system satisfies the project objective as an investigated, measured trade-off:
Independent Double DQN learns a reliability-first strategy (93.7% outage demand served,
versus 32.4% idle), MAPPO learns an economics-first strategy (lowest connected bill and
emissions among causal controllers), and transparent baselines bound what rules alone
achieve. The multi-agent decomposition, shared-reward training, provenance-aware
accounting, four evaluation methods and three XAI methods are implemented, tested and
reproducible from the submitted package.


## Addendum: comprehensive improvement round (14 Dec 2026)

After this report was first assembled, a pre-registered validation-only
improvement round (`improvement/PROTOCOL.md`) diagnosed and fixed MAPPO's weak
learning, increased both algorithms to 5 seeds, and added robustness testing
(random outage timing/duration and 24 scenarios), reward ablations,
per-feature XAI, an upgraded dashboard, and zero-shot generalization to
CoSSMic residential3/6. Improved MAPPO serves 99.6% of held-out synthetic
evening-outage demand (1.04 kWh unmet, 5-seed mean) versus 45.9% originally,
with validation score -0.074 versus -0.818. Full evidence, statistics and
remaining limitations: `improvement/IMPROVEMENT_REPORT.md`. The original
results above are preserved unchanged for comparison.
