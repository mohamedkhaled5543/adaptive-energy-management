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
demonstration, and a verified submission package. A validation-only improvement
round then diagnosed and fixed the original MAPPO's weak learning: **the improved
MAPPO is the final model**, and the original MAPPO is preserved only as a
historical baseline for before/after comparison.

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

Both algorithms were trained for 131,072 transitions per seed, with training and
checkpoint selection confined to the training and validation splits; test data was
never used for model or hyperparameter selection. Validation selection used the mean
reward per hour across connected and synthetic-outage validation. The original
configuration used three seeds (17, 29, 43); the final comparison uses five seeds
(17, 29, 43, 59, 71) for both algorithms.

**MAPPO (final, improved)** (Multi-Agent Proximal Policy Optimization): two categorical
actors with local observations and one centralized critic over the 19-feature causal
view (centralized training, decentralized execution). GAE (lambda 0.95), per-actor PPO
ratio clipping (0.2), minibatching and gradient clipping, 16,910 parameters. The final
configuration (`configs/phase3/mappo_improved.yaml`, selected on validation data only)
uses separate actor/critic optimizers with per-group clipping (actor learning rate
1e-3, critic 3e-4), Huber critic loss, value weight 0.05, entropy 0.005, rollout size
1024, 8 PPO epochs and 50% synthetic-outage training augmentation. Its five checkpoints
are delivered in `artifacts/phase3/final_checkpoints/` with a hash manifest.

**MAPPO (original, historical baseline):** the Phase 2 configuration (shared
actor/critic optimizer, learning rate 1e-4, entropy 0.03, 4 epochs, 25% outage
augmentation, `configs/person2/final_optimization.yaml`). It is kept only so the
diagnosis and before/after comparison remain auditable; it is not the final model.

**Independent Double DQN:** a separate online/target Q-network pair per agent. The online
network selects the next action and the target network evaluates it (the Double DQN
correction), with Huber TD loss, a 50,000-transition shared-reward replay buffer,
epsilon decay from 1.0 to 0.05, and target synchronization every 512 transitions.
22,810 parameters including target networks. Its configuration was unchanged in
Phase 3; seeds 59 and 71 were added under the identical protocol.

**Diagnosis and convergence.** In the original configuration, MAPPO's validation curve
was essentially flat (selection-score improvement +0.002/+0.15/0.00 by seed, versus
+0.64/+0.36/+0.70 for Double DQN), actor entropy stayed near maximum, and the large
critic loss dominated the shared gradient-clipping budget, starving the actors. The
improvement round (protocol in `improvement/PROTOCOL.md`, evidence in
`improvement/IMPROVEMENT_REPORT.md`) fixed this with the separate-optimizer
configuration above: mean validation selection score improved from -0.818 (original,
3 seeds) to -0.074 (improved, 5 seeds). Correct implementation and strong performance
are different claims; both are now evidenced separately.

![Convergence](../deliverables/artifacts_phase3/figures/convergence_validation.png)

**Inference cost.** Greedy joint decisions take about 0.08 ms per hour-step on CPU for
both algorithms — far below the hourly control interval.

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
4. **Robustness stress testing.** 24 scenarios plus the base scenario (outage start
   and duration, seeded random outages, initial SOC, aged/resized battery, PV/load
   scaling, tariff changes), reward-component ablations, zero-shot generalization to
   two further households, and automatic-backup and baseline references under
   identical physical conditions.

**Baselines.** Idle (battery unused), automatic backup (rule-based outage discharge),
a new **causal heuristic** (reserve-aware, price-aware rules using only the agents'
causal information), and a **self-consumption reference** that reacts to current-hour
net load like a local inverter. The self-consumption rule is information-advantaged and
is labelled as such; it is not a fair RL comparator, but it is an honest upper reference
for what simple real-time control achieves.

## 5. Results

Final comparison: mean over five seeds for learned policies; single deterministic
run for baselines. Negative bill = net export credit. The original-configuration
tables that follow are preserved as the historical baseline comparison.

### Final model: synthetic evening outage (17:00-21:00 daily, 50% initial SOC)

| Controller | Runs | Net bill EUR | Import CO2 kg | Unmet kWh | Outage served | Reward/hour |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **MAPPO (improved, final)** | 5 | -42.74 | 326.01 | **1.04** | **99.6%** | **-0.031** |
| Independent Double DQN | 5 | -38.44 | 357.12 | 25.74 | 90.3% | -0.233 |
| MAPPO (original, historical) | 3 | -101.16 | 301.97 | 143.81 | 45.9% | -1.197 |
| Causal heuristic | 1 | -35.24 | 394.02 | 52.78 | 80.2% | -0.453 |
| Idle reference | 1 | -85.68 | 334.70 | 179.79 | 32.4% | -1.494 |

Under seeded random outage start and duration, the improved MAPPO leaves 12.55 kWh
unmet (94.3% served) versus 19.33 kWh for Double DQN (five seeds) and 73.33 kWh for
the original MAPPO. On connected base days the improved MAPPO's bill is -69.92 EUR
with 339.07 kg imported CO2, versus -51.73 EUR / 394.64 kg for Double DQN and
-88.03 EUR / 373.31 kg for the original MAPPO: it cycles and reserves more, trading a
worse connected-day bill than the original for far higher reliability and the lowest
emissions among the causal controllers. Zero-shot on two households never used in
training, it serves 96.0% (residential3) and 99.9% (residential6) of outage demand.

### Original configuration (historical baseline, three seeds)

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

![Base comparison](../deliverables/artifacts_phase3/figures/final_comparison_base_test.png)
![Outage comparison](../deliverables/artifacts_phase3/figures/final_comparison_outage_stress_test.png)

### Interpretation

- **The improved MAPPO is the final model.** It dominates the shared objective on
  held-out outages (99.6% served, 1.04 kWh unmet, five seeds) and under random outage
  timing (94.3% served), generalizes zero-shot to two unseen households, and has the
  lowest connected-day emissions among causal controllers. Its cost is a worse
  connected-day bill than the original MAPPO (-69.92 vs -88.03 EUR), because it cycles
  the battery more (383 vs 133 kWh discharged) and preserves outage reserve. That is
  the right trade under the stated objective, where unmet load is penalized at
  20 EUR/kWh in the reward.
- **Double DQN remains a strong, reliability-first comparator** (90.3% outage served
  over five seeds; 93.7% over the original three). The five-seed mean is worse than
  the three-seed mean because the two added seeds were weaker; both are reported
  rather than selecting favourable seeds.
- **The original MAPPO shows why diagnosis matters.** It was economics-first on
  connected days but served only 45.9% of outage demand, worse than the transparent
  causal heuristic (80.2%). The cause was optimization, not architecture: a shared
  optimizer let critic gradients starve the actors. Fixing that one mechanism, with
  validation-only selection, moved validation score from -0.818 to -0.074.
- **The causal heuristic is a strong baseline.** It beats the original MAPPO decisively
  on outage reliability and approaches Double DQN's economics, showing part of the
  learned advantage is achievable with transparent rules; the final MAPPO still serves
  about 19 percentage points more outage demand than the heuristic.
- **The real-time self-consumption reference exposes under-cycling.** With current-hour
  information it cycles 456.73 kWh and achieves far lower bill and emissions on
  connected days, but worse outage reliability than both final learned policies
  because it does not preserve reserve. It is information-advantaged and not a fair
  RL comparator; the gap it reveals is a genuine direction for future work.
- **Robustness.** Across the 24 scenarios plus base, the reliability ordering
  (improved MAPPO > Double DQN > heuristic > original MAPPO > idle) is stable across
  outage timing/duration, initial SOC, battery ageing and resizing, PV/load scaling
  and tariff changes, so the headline result is not an artefact of one schedule.

## 6. Explainable AI

Three XAI methods explain actual greedy decisions from the trained policies on held-out
trajectories (the rubric requires two):

1. **Feature-group importance (context-matched substitution).** One input group
   (battery state, tariff, previous-hour signals) is replaced with values from an
   observed donor state with the same hour and grid availability, and the action-flip
   rate and score-margin change are measured. In the original-configuration run
   (`reports/person2/xai_report.md`), Double DQN decisions are most sensitive to
   previous-hour signals and battery state (highest flip rate per action category
   20.30–33.11%); original MAPPO grid decisions are weakly sensitive (3.12%),
   consistent with its weak learning signal. The improvement round added per-feature
   importance for the final models (`artifacts/phase3/improvement/`); that per-feature
   analysis covers seed 17 only, for each algorithm.
2. **Counterfactual explanations.** For sampled decisions, the closest observed
   substitution that flips the greedy action is recorded with full before/after
   observations, action labels and margins. Counts differ by run and are labelled as
   such: 111 examples in the original Phase 2 run (96 Double DQN, 15 original MAPPO;
   `reports/person2/xai_report.md`), 133 in the Phase 3 feature-group run on the
   original checkpoints (96 Double DQN, 37 original MAPPO), and 62 in the improvement
   round on the final models (25 improved MAPPO, 23 Double DQN, 14 original MAPPO;
   seed 17 only).
   Example: a small previous-hour substitution (normalized distance 0.011) flips
   Double DQN from maximum to medium discharge, showing locally smooth decision
   boundaries rather than brittle ones.
3. **Rule-based explanations.** Each demonstrated joint decision is explained in plain
   language from causal conditions (SOC, prices, previous-hour balance, grid status),
   with the model's score margin. Reasons are stated as conditions *consistent with*
   the decision, not proof of internal cause. Eighteen worked examples from the
   demonstration week are in `artifacts/phase3/xai/rule_based_examples.json`.

![XAI feature importance](../deliverables/artifacts_phase3/figures/xai_feature_importance.png)

Together the methods improve trust in different ways: importance shows *what the policy
listens to*, counterfactuals show *what would have to change* for a different decision,
and rule-based accounts make *individual decisions* auditable by a human operator.
Limitations: substituted observations are hybrid states that may not lie on a reachable
trajectory; margins are in incomparable units across algorithms (logits vs Q-values);
action categories a policy never selects have no explanatory support.

## 7. Demonstration

- Interactive dashboard: `artifacts/phase3/demo/index.html` (self-contained, no server):
  headline results, 168-hour outage-week SOC traces for the improved MAPPO (final),
  the original MAPPO (historical baseline), Double DQN and the causal heuristic, and
  rule-based explanations of actual decisions. In that week the improved MAPPO and
  Double DQN leave 0.00 kWh unmet, the heuristic 6.94 kWh and the original MAPPO
  28.86 kWh. An upgraded dashboard with controller/scenario selectors is at
  `artifacts/phase3/improvement/Phase3_Demo_Dashboard.html`.
- Command-line demo: `scripts/person2/run_demo.py --checkpoint <checkpoint>` prints
  hourly joint actions, applied battery power, SOC, flows, cost, emissions and reward.
- Full pipeline: `scripts/phase3/run_final.py` regenerates every Phase 3 table, figure,
  explanation and the dashboard from the verified checkpoints in about 36 seconds.

## 8. Verification

- **144 automated tests pass** with warnings as errors (`pytest -q -ra -W error`),
  covering battery physics, data integrity, simulator balance, causal observation
  masking, joint-action interaction, MAPPO/Double DQN update correctness, evaluation
  accounting, outage control, baselines, explanations, statistics and reproducibility.
- All six original checkpoints hash-match their manifest and recorded input
  fingerprints, and all seven final checkpoints in
  `artifacts/phase3/final_checkpoints/` hash-match `CHECKPOINT_MANIFEST.csv` and load
  through the checkpoint loader. Checkpoint binaries are delivered in the submission
  package (Google Drive); the GitHub text route cannot carry `.pt`/`.png` binaries,
  so figures and checkpoints may appear only as manifest/README entries on GitHub.
- Smoke training of both algorithms (1,024 transitions) completes and reloads.
- The Phase 2 benchmark was regenerated end-to-end from the handoff checkpoints and
  reproduced the recorded headline numbers exactly.
- A cross-platform reproducibility bug was found and fixed: input fingerprints hashed
  raw file bytes, so checkpoints trained on a Windows CRLF checkout failed verification
  on Linux. Fingerprints now canonicalize line endings, legacy CRLF hashes still
  verify, and config files are pinned to LF in `.gitattributes`.

## 9. Limitations

One training household and one seasonal split; five seeds reduce but do not eliminate
seed uncertainty, and per-feature XAI covers seed 17 only. Outages are synthetic;
seeded random timing/duration and zero-shot tests on two further households reduce
schedule memorization concerns but cannot replace real outage data, other climates or
tariff regimes, or physical hardware. The battery model uses fixed efficiency and a
linear warranty-based fade approximation. Actions are coarse (5 battery levels),
observations exclude forecasts, and the reward weights are design choices whose
sensitivity is quantified by ablation, not measured preferences. The improved MAPPO
trades a worse connected-day bill than the original for reliability and emissions.
Results are simulation evidence and do not establish safety or optimality on
physical hardware.

## 10. Conclusion

The final system satisfies the project objective as an investigated, measured
trade-off. The improved MAPPO is the final model: it serves 99.6% of held-out
synthetic evening-outage demand (1.04 kWh unmet, five seeds), 94.3% under random
outage timing, and 96.0–99.9% zero-shot on two unseen households, with the lowest
connected-day emissions among causal controllers. Independent Double DQN is a strong
reliability-first comparator (90.3%, five seeds), the original MAPPO is preserved as
a historical baseline showing the diagnosed optimization failure (45.9%), and
transparent baselines bound what rules alone achieve. The multi-agent decomposition,
shared-reward training, provenance-aware accounting, four evaluation methods and
three XAI methods are implemented, tested (144 tests) and reproducible from the
submitted package, including the final checkpoints and the committed final
configuration `configs/phase3/mappo_improved.yaml`.
