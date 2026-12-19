# Adaptive Energy Management — runnable source code

This folder is a complete, runnable copy of the project mirroring the
repository layout, included so the submission package runs as delivered.
Start with [HOW_TO_RUN_FROM_PACKAGE.md](HOW_TO_RUN_FROM_PACKAGE.md): it gives
the exact setup, test (144 tests), final-pipeline and demo commands.

Layout: `src/` (simulator, agents, MAPPO and Independent Double DQN, Phase 3
pipeline), `configs/` (including `configs/phase3/mappo_improved.yaml`, the
final model configuration), `scripts/person2/` and `scripts/phase3/`,
`tests/`, `data/raw/` (OPSD, Ember and SMARD raw files with checksums) and
`data/processed/`, plus the `artifacts/` the pipeline reads — Phase 2 final
optimization results, the original checkpoints (historical baseline) and
`artifacts/phase3/final_checkpoints/` (the 5 improved MAPPO final models and
Double DQN seeds 59/71).

The improved MAPPO is the final, default model (99.6% of synthetic
evening-outage demand served on held-out data, 1.04 kWh unmet, 5 seeds); the
original MAPPO (45.9% served) is preserved only as a historical baseline.
Six numbered presentation notebooks covering the whole project (01 data/simulator, 02 state/reward/agents, 03 MAPPO, 04 Double DQN, 05 multi-agent final model, 06 evaluation/XAI, with executed outputs and live building/training) are in `notebooks/`; install `requirements-notebooks.txt` to run them. Reports are in the neighbouring Phase 2 `implementation_report/` folder and
the Phase 3 folder of this package. Repository:
https://github.com/mohamedkhaled5543/adaptive-energy-management
(branch `phase3-final-completion`).
