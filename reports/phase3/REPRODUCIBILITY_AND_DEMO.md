# Phase 3 Reproducibility and Demonstration Guide

## Environment

Python 3.12 or 3.13, CPU only. Dependencies are pinned in `requirements-rl.txt`
(PyTorch CPU, Gymnasium, NumPy, pandas, matplotlib, pytest).

Linux / macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-rl.txt
PYTHONPATH=src .venv/bin/python -m pytest -q -ra -W error
```

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-rl.txt
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m pytest -q -ra -W error
```

Expected: **142 passed**.

## Regenerate everything

```bash
# Phase 2 benchmark from the verified checkpoints (fresh output directory)
.venv/bin/python -W error scripts/person2/evaluate.py \
  --output artifacts/person2/final_optimization_replay \
  --checkpoints artifacts/person2/gui_handoff/checkpoints \
  --all-heldout --reference-auto-backup
.venv/bin/python -W error scripts/person2/compare_algorithms.py \
  --output artifacts/person2/final_optimization_replay

# Phase 3 final pipeline: baselines, statistics, XAI summaries, figures, dashboard
.venv/bin/python -W error scripts/phase3/run_final.py
```

The Phase 3 pipeline verifies checkpoint hashes before computing anything and refuses
to proceed if verification fails. Full run: about 36 seconds on CPU. `--quick` evaluates
baselines on the base and outage scenarios only.

## Retrain (optional, not required for grading)

```bash
.venv/bin/python -W error scripts/person2/train_mappo.py \
  --config configs/person2/final_optimization.yaml --output artifacts/retrain --jobs 3
.venv/bin/python -W error scripts/person2/train_double_dqn.py \
  --config configs/person2/final_optimization.yaml --output artifacts/retrain --jobs 3
```

Each seed is 131,072 transitions, about 6.5 minutes on one CPU core. Training refuses
to overwrite existing artifacts; always use a fresh output directory. `--smoke` runs
1,024 transitions for a fast end-to-end check.

## Demonstration (for the project discussion)

1. Open `artifacts/phase3/demo/index.html` in any browser (no server needed).
   Show the headline table, then the 168-hour SOC traces: Double DQN preserves and
   discharges reserve during the 17:00–21:00 outages and leaves 0.00 kWh unmet that
   week; MAPPO leaves 28.86 kWh; the causal heuristic leaves 6.94 kWh.
2. Expand a rule-based explanation and walk through one joint decision: Battery
   setpoint, Grid permissions, SOC, prices and score margin.
3. Live CLI demo of either algorithm:

```bash
.venv/bin/python scripts/person2/run_demo.py \
  --checkpoint artifacts/person2/gui_handoff/checkpoints/double_dqn_seed17.pt
.venv/bin/python scripts/person2/run_demo.py \
  --checkpoint artifacts/person2/gui_handoff/checkpoints/mappo_seed17.pt
```

4. Talking points that match the evidence: Double DQN = reliability-first
   (93.7% outage served); MAPPO = economics-first on connected days but weak
   reliability; causal heuristic baseline = strong transparent reference;
   self-consumption reference shows learned policies under-cycle. Outages are
   synthetic; one household; three seeds.

## Submission package

```bash
.venv/bin/python scripts/phase3/build_submission.py --output submission_package
```

Creates `Phase 1/`, `Phase 2/`, `Phase 3/` folders and a zip, matching the official
submission structure. Complete the team-information sheet in Phase 1 before uploading
the folder to Google Drive and submitting the single Drive link through the official form.
