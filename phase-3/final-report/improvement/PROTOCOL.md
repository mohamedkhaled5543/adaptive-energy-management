# Comprehensive improvement protocol (pre-registered before new experiments)

Date: 2026-12-14. Branch: `phase3-final-completion`. Nothing is pushed.

## Rules
- Test split is never used for hyperparameter, checkpoint, or configuration selection.
- Checkpoint selection remains validation-only (mean connected + synthetic-outage
  validation reward/hour), exactly as in the original Phase 2 protocol.
- Original checkpoints, tables, and reports are preserved unchanged; all new
  work lives under `artifacts/phase3/improvement/` and is compared against them.
- No performance target is imposed on MAPPO. Negative results are reported.
- Every run records its full config, reward config, seed, runtime, validation
  curve, and update diagnostics.

## Diagnosis motivating the MAPPO experiments
In the original MAPPO runs, mean actor entropy stayed near its maximum
(battery 1.568 of ln5=1.609; grid 2.068 of ln8=2.079), policy loss was ~0,
critic value loss averaged 217.6, and pre-clip gradient norm averaged 28.6
against a clip of 0.5. Hypothesis: with one shared optimizer, the large critic
loss (returns contain the 20/kWh unmet-load penalty) dominates the shared
gradient-clipping budget and starves the actors. The fix candidates are
separate actor/critic optimizers with per-group clipping, a Huber critic loss,
a lower value weight, lower entropy, and a higher actor learning rate. These
are standard MAPPO implementation choices, not changes to the task, reward,
agents, or evaluation.

## Stage 1 — MAPPO screening (validation only)
Budget 49,152 steps, validation every 16,384, seeds 17 and 29, seven
candidate packages (see `scripts/phase3/run_improvement_experiments.py`):
control, separate-optimizers-only, Huber+low value weight, separate package,
stronger actor, separate+50% outage augmentation, separate+longer horizon.
Estimated cost: ~2.5 min/run, 14 runs, ~20-35 min wall on this machine.
Selection metric: mean best validation selection score across the two seeds,
with final entropy and outage validation served fraction as diagnostics.

## Stage 2 — MAPPO confirmation (validation only)
Top two screening packages at the full 131,072-step budget, seeds 17/29/43.
The winner (by mean validation score) becomes the final MAPPO configuration.
If no package beats the control on validation, the original configuration is
kept and that is reported.

## Stage 3 — Final training, at least 5 seeds per algorithm
MAPPO: final configuration, seeds 17/29/43/59/71 at 131,072 steps (reusing
confirmation runs for overlapping seeds/config). Double DQN: original
configuration; existing seeds 17/29/43 preserved, new seeds 59/71 trained
identically. Test evaluation happens once, after all selection is frozen.

## Stage 4 — Robustness (test split, evaluation only)
Randomized outage start/duration (seeded, pre-registered schedules), fixed
outages at other hours/durations, initial SOC 20/50/80%, aged battery,
reserve SOC, low/high PV, high load, flat tariff, spot export, price
volatility. Controllers: final MAPPO (5 seeds), final Double DQN (5 seeds),
original MAPPO/DQN (3 seeds) for comparison, idle, causal heuristic,
self-consumption reference (labelled information-advantaged).

## Stage 5 — Reward ablations (validation selection, test reported once)
Double DQN (the selected policy) retrained at a common 65,536-step budget,
seeds 17/29, under: control reward; no degradation penalty; no terminal
inventory settlement; doubled terminal settlement; no emissions weight;
unmet-load weight halved (10) and doubled (40). This isolates how each reward
component shapes learned behaviour. Ablation policies are evidence about the
objective, not candidates to replace the final policy based on test results.

## Stage 6 — XAI strengthening
Per-feature context-matched substitution importance (not only feature
groups), counterfactual examples, and rule-based explanations of actual
decisions before/during/after outages, for final MAPPO and Double DQN.

## Stage 7 — Generalization
Zero-shot evaluation on CoSSMic residential3 and residential6 (same raw file,
PV + import + export meters) using the same prices/carbon/tariff/battery and
the same calendar test days, with household-specific quality filtering.
Plus configuration generalization (battery capacity/power, PV/load scale)
on the original household. No retraining on the new households.

## Stage 8 — Demo, documentation, packaging
Dashboard with controller/scenario selection, hour slider, SOC/flow charts,
and per-decision explanations. Updated final report addendum, traceability,
submission package rebuild, full test suite, link and hash verification.

## Amendment 1 (2026-12-14, after Stage 1 screening, before any test use)
Screening winner was `separate_strong_actor` (mean validation -0.521 vs
control -0.895); second was `separate_outage50` (-0.752). Before confirmation,
a Stage-2 validation-only refinement screens six neighbours of the winner
(strong+50% outage augmentation, actor LR 5e-4 / 2e-3, rollout 2048,
8 epochs, entropy 0.001) at the same 49,152-step budget and seeds. The top
two packages overall then go to full-budget confirmation.

## Amendment 2 (2026-12-14, after Stage 2, before any test use)
Stage-2 winner `strong_epochs8` (mean validation -0.218 at 49k steps), second
`strong_outage50` (-0.285). One combination candidate
(`strong_epochs8_outage50`) is screened at the same budget/seeds; the top two
packages overall then go to full-budget confirmation on seeds 17/29/43.
