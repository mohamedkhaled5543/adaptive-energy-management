# How to run from this submission package

The complete, runnable copy of the project is in the Phase 2 folder, under
`source_code/`. It mirrors the repository layout (`src/`, `configs/`,
`scripts/person2/`, `scripts/phase3/`, `tests/`, `data/raw/`,
`data/processed/`, and the `artifacts/` the pipeline reads), so every command
below works from that folder exactly as delivered — no files need to be moved
or copied between phase folders. The Phase 3 folder holds the official final
deliverables (final implementation, final report, results); the duplication
between the folders is intentional, so the package both satisfies the official
structure and runs as delivered.

## Setup (from `Phase 2 .../source_code/`)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-rl.txt
```

Windows PowerShell: `py -m venv .venv`, then
`.venv\Scripts\python.exe -m pip install -r requirements-rl.txt`, and use
`.venv\Scripts\python.exe` in place of `.venv/bin/python` below.

## Verify: full test suite (144 tests)

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q -ra -W error
```

Expected: `144 passed`. The raw OPSD, Ember and SMARD files are included
under `data/raw/`, so the checksum and dataset tests run offline.

## Run the final system

```bash
.venv/bin/python scripts/phase3/run_final.py
```

This verifies all 13 checkpoints (6 original Phase 2 models, kept as the
historical baseline, plus the 7 final checkpoints: 5 improved MAPPO seeds and
Double DQN seeds 59/71), evaluates the baselines, and regenerates the demo
dashboard and verification record under `artifacts/phase3/`. In the demo week
the improved MAPPO and Double DQN leave 0.00 kWh unmet, the causal heuristic
6.94 kWh and the original MAPPO 28.86 kWh.

## CLI demo with the final model

```bash
PYTHONPATH=src .venv/bin/python scripts/person2/run_demo.py \
  --checkpoint artifacts/phase3/final_checkpoints/mappo_improved_seed17.pt
```

Expected: the improved MAPPO serves the full synthetic evening outage
(0 kWh unmet). To run the original Phase 2 MAPPO (historical baseline)
instead, pass its checkpoint explicitly:
`--checkpoint artifacts/person2/gui_handoff/checkpoints/mappo_seed17.pt`
(expected: 28.86 kWh unmet in the demo week).

## Presentation notebooks

Six numbered notebooks in `notebooks/` (01 data/simulator, 02 state/reward/
agents, 03 MAPPO, 04 Double DQN, 05 multi-agent final model, 06 evaluation/
XAI) present the whole project with live building/training cells and saved
outputs. Install their extra dependencies and select the `.venv` kernel:

```bash
.venv/bin/python -m pip install -r requirements-notebooks.txt
```

Open them from this `source_code/` folder, with the Phase 3 folder extracted
next to the Phase 2 folder so notebook 06 can find the Phase 3 results and
figures. Run All top to bottom; the live-training cells are shortened
demonstrations (8,192 steps) and take a few minutes on a laptop.

## Notes on package contents

- Screening and ablation checkpoint binaries (`*.pt` under the improvement
  screening/ablation runs) are excluded from this package to keep it small;
  their configs, logs, CSVs and results are included, and the final
  checkpoints are included in full. Nothing needed to run or verify the final
  system is excluded.
- Upload the three phase folders to Google Drive; do not upload the zip
  archives alongside them.
