# Reproducing the final Phase 2 optimization

The existing Windows CPU environment uses CPython 3.13.14, PyTorch 2.12.1+cpu and Gymnasium 1.3.0. From the repository root, the commands below reproduce the separate optimization run. Use a fresh output directory to preserve recorded evidence.

```powershell
$AemPy = ".\.venv\Scripts\python.exe"
$AemRun = "artifacts/person2/final_optimization_reproduction"
$AemPrevious = "artifacts/person2/engineering_audit"
$AemTransfer = "$AemRun/historical_policy_transfer"
$AemConfig = "configs/person2/final_optimization.yaml"

& $AemPy -m pip install -r requirements-rl.txt
& $AemPy -m pytest -q -ra -W error

& $AemPy -W error scripts/person2/train_mappo.py --config $AemConfig --output "$AemRun/smoke" --smoke
& $AemPy -W error scripts/person2/train_double_dqn.py --config $AemConfig --output "$AemRun/smoke" --smoke
& $AemPy -W error scripts/person2/train_mappo.py --config $AemConfig --output $AemRun --jobs 3
& $AemPy -W error scripts/person2/train_double_dqn.py --config $AemConfig --output $AemRun --jobs 3

& $AemPy -W error scripts/person2/evaluate.py --output $AemTransfer --checkpoints "$AemPrevious/checkpoints" --outage-control agent --all-heldout
& $AemPy -W error scripts/person2/compare_algorithms.py --output $AemTransfer --training-output $AemPrevious
& $AemPy -W error scripts/person2/evaluate.py --output $AemRun --all-heldout --reference-auto-backup
& $AemPy -W error scripts/person2/compare_algorithms.py --output $AemRun --prior-output $AemTransfer
& $AemPy -W error scripts/person2/audit_dispatch.py --output $AemRun --all-heldout --outage-control agent
& $AemPy -W error scripts/person2/generate_plots.py --output $AemRun
& $AemPy -W error scripts/person2/generate_optimization_diagnostics.py --output $AemRun
& $AemPy -W error scripts/person2/generate_report.py --output $AemRun

& $AemPy -W error scripts/person2/run_demo.py --checkpoint "$AemRun/checkpoints/mappo_seed17.pt"
& $AemPy -W error scripts/person2/run_demo.py --checkpoint "$AemRun/checkpoints/double_dqn_seed17.pt"
git diff --check
```

## Evaluation-only reproduction

Use a fresh path and read the audited weights directly:

```powershell
$AemPy = ".\.venv\Scripts\python.exe"
$AemFrozen = "artifacts/person2/final_optimization"
$AemReplay = "artifacts/person2/final_optimization_replay"
& $AemPy -W error scripts/person2/evaluate.py --output $AemReplay --checkpoints "$AemFrozen/checkpoints" --all-heldout --reference-auto-backup
& $AemPy -W error scripts/person2/compare_algorithms.py --output $AemReplay --training-output $AemFrozen --prior-output "$AemFrozen/historical_policy_transfer"
```

The model records include the training seed, selected step, resolved outage authority, reward definition, observation and action specifications, and SHA-256 input fingerprints. Per-seed outputs are independent when training with multiple workers. Each worker uses one CPU thread and seeded deterministic training. The exact interim optimizer state and replay are outside the inference checkpoint. Earlier checkpoints lacking an explicit outage mode use the simulator's configured automatic backup unless an evaluation override is supplied.

[Final configuration](../../configs/person2/final_optimization.yaml) · [Reward configuration](../../configs/person2/reward.yaml) · [Evaluation protocol](../../artifacts/person2/final_optimization/evaluation/evaluation_protocol.json)
