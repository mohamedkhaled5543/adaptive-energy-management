# Adaptive Energy Management with Multi-Agent Reinforcement Learning

A reproducible study of how two cooperative controllers manage a residential solar PV battery and grid connection. The controllers balance electricity bills, import emissions, battery wear and reliable supply while operating with information available before each hourly decision.

## System and data

The simulator uses measured PV and household meter data from OPSD/CoSSMic residential4 in Konstanz, Germany, during 2016–2017. It combines those measurements with Ember day-ahead prices, German tariff assumptions and SMARD generation-mix carbon estimates. The battery model represents a 13.5 kWh AC-coupled Tesla Powerwall 2, with 5 kW charge/discharge limits and 90% configured round-trip efficiency. Source documentation, assumptions and checksums are in [data/raw/SOURCES.md](data/raw/SOURCES.md) and [the Person 1 engineering report](reports/person1/technical_assumptions.md).

```mermaid
flowchart LR
    Obs[Causal hourly observations] --> Battery[Battery agent]
    Obs --> Grid[Grid agent]
    Battery --> Joint[Joint control action]
    Grid --> Joint
    Joint --> Sim[PV, battery and grid simulator]
    Sim --> Obs
    Sim --> Reward[Shared reward]
    Sim --> Ledger[PV, grid and unknown energy provenance]
    Ledger --> Results[Energy, cost and reliability metrics]
```

The Battery Agent chooses a feasible charge/discharge level, including during outages in the final benchmark. The Grid Agent selects export and grid-charging permissions and voluntary PV curtailment when the grid is available. MAPPO trains separate categorical actors with a centralized critic. Independent Double DQN trains two online/target Q-network pairs from shared-reward transitions. Both deploy decentralized greedy policies with the same observation boundary and action catalogue. Automatic battery backup remains available as a separate reference control mode.

The team reward accounts for the operating bill, imported emissions, unmet demand, battery degradation, voluntary curtailment, and the difference between requested and applied battery power outside automatic backup. Terminal inventory is settled on an AC-deliverable basis. The source ledger separates PV, grid and unknown reset energy, allowing the autarky metric to count only realized local PV supply. See the [architecture diagrams](docs/01_engineering_architecture.md) and [technical audit](reports/person2/FINAL_TECHNICAL_AUDIT.md).

## Evaluation and results (original Phase 2 configuration, historical baseline)

> **Final-model decision:** the improved MAPPO configuration described under
> "Comprehensive improvement round" below is the project's final MAPPO model
> and the one used for the final system, demo and headline Phase 3 results.
> The original MAPPO below is preserved only as a historical baseline so the
> diagnosis, fix and before/after comparison remain reproducible. It is not
> the deployed or recommended policy.

Each learner used three seeds and 131,072 steps per seed, with training and model selection confined to the seasonal training and validation splits. Both learned policies and idle were evaluated under the same agent-controlled dispatch rules on all 99 eligible test days across 12 seasonal scenarios. The evaluation reports pooled KPIs, paired results across seeds, a same-protocol replay of the previous policies, and a separate automatic backup reference.

All controllers served all base-test demand. MAPPO lowered the mean base operating bill to −€88.03 and imported emissions to 373.31 kg CO₂, versus −€64.68 and 417.89 kg for idle. Under the standard synthetic outage, Double DQN served 93.73% of outage demand and left 16.68 kWh unmet, versus 143.81 kWh for MAPPO and 179.79 kWh for idle. Double DQN had the better validation score for the shared objective. Negative bills represent net export credit.

[Final Phase 2 report](reports/person2/PHASE2_FINAL_REPORT.md) · [Numerical results](reports/person2/PHASE2_RESULTS.md) · [Complete benchmark table](artifacts/person2/final_optimization/evaluation/benchmark_report.md)

![Outage comparison by starting SOC](artifacts/person2/final_optimization/figures/outage_robustness.png)

*Figure files (`.png`) and checkpoint binaries (`.pt`) are included in the submission package; the GitHub text route cannot carry binaries, so some figure links may not render on GitHub.*

[MAPPO learning curve](artifacts/person2/final_optimization/figures/mappo_learning_curve.png) · [Double DQN learning curve](artifacts/person2/final_optimization/figures/double_dqn_learning_curve.png) · [Validation stability](artifacts/person2/final_optimization/figures/training_stability.png) · [Action distributions](artifacts/person2/final_optimization/figures/action_distributions.png)

## Phase 3 final system

Phase 3 integrates the final system: transparent baselines (causal heuristic and a
labelled real-time self-consumption reference), paired bootstrap comparison, convergence
and latency analysis, three XAI methods on actual decisions (feature-group importance,
counterfactuals, rule-based explanations), and an interactive demonstration dashboard
(`artifacts/phase3/improvement/Phase3_Demo_Dashboard.html`, self-contained).
The final MAPPO model is the improved configuration below; the original MAPPO
configuration is retained only as a historical baseline. Headline held-out
results for the final system: improved MAPPO serves 99.6% of synthetic-outage
demand (1.04 kWh unmet, 5-seed mean) versus 90.3% for Double DQN (25.74 kWh,
5 seeds), 80.2% for the causal heuristic and 32.4% for idle. On connected
days improved MAPPO has the lowest emissions among causal controllers
(339.07 kg CO2) with a -69.92 EUR mean bill; the original MAPPO's lower
connected-day bill (-88.03 EUR) came with only 45.9% outage coverage because
it did not preserve a useful reserve. The real-time self-consumption
reference remains an information-advantaged bound, not a fair RL comparator.
See the
[final report](reports/phase3/FINAL_REPORT.md),
[traceability matrix](reports/phase3/TRACEABILITY_MATRIX.md) and
[audit and fixes](reports/phase3/AUDIT_AND_FIXES.md).

### Comprehensive improvement round

A validation-only improvement round, run under a written protocol, audited why the original
MAPPO learned weakly and fixed it. Problems found and solved:

1. **Actors barely learned.** Actor entropy stayed near its maximum
   (battery 1.568/1.609, grid 2.068/2.079) and policy loss was ~0.
2. **Critic-dominated gradient clipping.** With one shared optimizer, the
   large critic loss (mean 217.6; returns contain the 20/kWh unmet penalty)
   and pre-clip gradient norm (mean 28.6 vs a 0.5 clip) starved the actors.
   Fixed with separate actor/critic optimizers and per-group clipping, plus
   a Huber critic loss and value weight 0.05.
3. **Actor updates too weak.** Actor LR 1e-4 with 4 epochs was raised to
   1e-3 with 8 epochs (critic LR 3e-4, entropy 0.005, rollout 1024), selected
   on validation only.
4. **Too little outage experience.** Synthetic-outage training augmentation
   was raised from 25% to 50% of episodes so reserve-keeping is learned, then
   verified on fixed and seeded-random outage timing/duration.
5. **Weak evidence base.** Both algorithms were increased to 5 seeds, with
   robustness, reward ablations, per-feature XAI and zero-shot generalization
   to two additional households.

The improved configuration is the final MAPPO model used everywhere in the
final system. The original configuration and checkpoints are preserved
unchanged as a historical baseline for the before/after comparison; they are
not used as the final policy. Improved MAPPO validation score improved
from -0.818 to -0.074 (5-seed mean); on the held-out synthetic evening outage
it serves 99.6% of outage demand (1.04 kWh unmet) versus 45.9% (143.81 kWh)
for the original MAPPO and 90.3% (25.74 kWh, 5 seeds) for Double DQN, and it
also leads under seeded random outage timing/duration and zero-shot on two
additional CoSSMic households. Robustness (24 scenarios plus base), reward ablations,
per-feature XAI and an upgraded interactive dashboard are documented in the
[improvement report](reports/phase3/improvement/IMPROVEMENT_REPORT.md) and
[protocol](reports/phase3/improvement/PROTOCOL.md); artifacts are in
`artifacts/phase3/improvement/`. Test data was never used for selection.

## Run locally

Use Python 3.12 or 3.13 and the project's virtual environment. Linux/macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-rl.txt
PYTHONPATH=src .venv/bin/python -m pytest -q -ra -W error
.venv/bin/python scripts/phase3/run_final.py
.venv/bin/python scripts/person2/run_demo.py --checkpoint artifacts/phase3/final_checkpoints/mappo_improved_seed17.pt
.venv/bin/python scripts/person2/run_demo.py --checkpoint artifacts/person2/gui_handoff/checkpoints/double_dqn_seed17.pt
```

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-rl.txt
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m pytest -q -ra -W error
.\.venv\Scripts\python.exe scripts/phase3/run_final.py
```

The demo loads a saved checkpoint and shows proposed actions, applied battery power, supply by source, reward, emissions and unmet demand during synthetic outages. The [Phase 3 reproducibility guide](reports/phase3/REPRODUCIBILITY_AND_DEMO.md) includes retraining, evaluation replay and submission packaging commands.

## Repository organization by phase

The repository is organized around the three official project phases. Each
phase folder states its official deliverables and links directly to the
code, reports, results and demonstration that satisfy them. Shared source
code stays in `src/`, `configs/` and `tests/` because Phase 3 builds on the
Phase 2 implementation; duplicating it per phase would break imports and
reproducibility. The submission builder
(`scripts/phase3/build_submission.py`) assembles the literal Phase 1/2/3
folders with copies for the Google Drive submission.

| Phase | Official deliverables | Folder |
| --- | --- | --- |
| Phase 1 | Project Description and Team Information | [`phase-1/`](phase-1/README.md) |
| Phase 2 | Source Code, Implementation Report, Experimental Results, Demonstration | [`phase-2/`](phase-2/README.md) |
| Phase 3 | Final Project Implementation, Final Report, Remaining Deliverables | [`phase-3/`](phase-3/README.md) |

## Repository layout

| Path | Contents |
| --- | --- |
| `src/aem/` | Physical models, causal observation interface, controllers and RL algorithms |
| `configs/` | Physical assumptions, scenarios and training/reward settings |
| `data/` | Raw provenance, frozen processed data and split metadata |
| `scripts/person2/` | Train, demo, evaluate, compare, audit and report |
| `tests/` | Physical, causal-observation, reward, algorithm and integration tests |
| `artifacts/person2/final_optimization/` | Final training diagnostics, regenerated evaluation, figures and XAI |
| `artifacts/phase3/final_checkpoints/` | Final checkpoints: 5 improved MAPPO + Double DQN seeds 59/71, with hash manifest |
| `artifacts/person2/gui_handoff/checkpoints/` | Six original Phase 2 checkpoints (3 seeds x 2 algorithms; original MAPPO = historical baseline) |
| `src/aem/phase3/`, `scripts/phase3/`, `artifacts/phase3/` | Phase 3 baselines, statistics, explanations, final pipeline, dashboard and results |
| `reports/phase3/` | Final report, traceability matrix, audit and reproducibility guide |
| `artifacts/person2/engineering_audit/` | Preserved earlier experiment with automatic outage backup |
| `reports/person2/` | Technical audit, comparative findings, reproducibility and portfolio summary |

## Scope and limitations

Training covers one measured household (zero-shot generalization to two further households is reported in the improvement round). The outages are synthetic, initial battery energy has unknown origin, and the linear warranty-based fade model extrapolates beyond its documented reference under the default EOL policy. Learned policies can leave demand unmet when storage and PV cannot sustain an outage. Further research could test multiple households, random outage timing, validated aging curves and explicit reliability constraints. Phase 3 adds feature-importance, counterfactual and rule-based explanations of actual decisions. Code is MIT-licensed and the underlying data retains the terms listed in the source record.
