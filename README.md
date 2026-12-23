# Adaptive Energy Management for Renewable Energy Systems

Two cooperative reinforcement-learning agents — a **Battery Agent** and a
**Grid Agent** — manage a residential solar PV battery and grid connection,
balancing electricity bills, import emissions, battery wear and reliable
supply, using only information available before each hourly decision.

## Demo

Watch the project demonstration video:
[Adaptive Energy Management — Demo Video](https://drive.google.com/file/d/1im2KTFcfjiJCoA-HnhxYEbf8UxwCVzDC/view?usp=drivesdk)

## Final results

| Model | Synthetic evening-outage demand served (held-out, 5-seed mean) |
|---|---|
| **Improved MAPPO (final model)** | **99.6%** (1.04 kWh unmet) |
| Independent Double DQN | 90.3% |
| Original MAPPO (historical baseline, preserved) | 45.9% |

- The improved MAPPO uses separate actor/critic optimizers and was selected
  on validation data only.
- The original model is kept in the package as the baseline that makes the
  before/after comparison honest.
- **144 tests** cover the simulator, agents, training, evaluation and XAI.
- Evaluation includes robustness scenarios, ablation, generalization checks
  and explainability (XAI) analysis of actual decisions.

## Repository structure

```text
phase-1/   Project description, team information and the Phase 1 report
phase-2/   Source code (complete runnable copy), implementation report,
           experimental results and demonstration material
phase-3/   Final implementation, final report and deliverables:
           robustness/ablation/XAI results, demo dashboard and the
           final model checkpoints
```

The duplication between `phase-2/source_code/` and
`phase-3/final_implementation/` is intentional: the Phase 2 folder is the
complete runnable copy of the project, and the Phase 3 folder holds the
official final deliverables, so the package both satisfies the official
structure and runs as delivered.

Six numbered presentation notebooks (data/simulator, state/reward/agents,
MAPPO, Double DQN, multi-agent final model, evaluation/XAI) are in
`phase-2/source_code/notebooks/` and `phase-3/final_implementation/notebooks/`,
with saved outputs included.

## How to run

The runnable copy is `phase-2/source_code/`. From that folder, create a
Python virtual environment and install the RL requirements
(`requirements-rl.txt`), then run the test suite with `PYTHONPATH=src` and
pytest (expected: 144 passed), or run the final-system script under
`scripts/phase3/`. The raw OPSD, Ember and SMARD datasets are included under
`data/raw/`, so checksum and dataset tests run offline. The notebooks need
the extra dependencies in `requirements-notebooks.txt`.

## Status

This repository holds the **final submitted version** of the project,
organized by phase. The same final package is shared on
[Google Drive](https://drive.google.com/drive/folders/1CuQSlDQeaoGDDjfhnXXO6OWyZzXcfGwM).

## License

MIT — see [LICENSE](LICENSE).
