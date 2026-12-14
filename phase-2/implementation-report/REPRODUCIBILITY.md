# Reproduce the engineering audit

From the repository root in PowerShell, use the existing CPython 3.13 virtual environment. The CPU path was exercised with PyTorch 2.12.1+cpu and Gymnasium 1.3.0. To create a new project-local environment, run `python -m venv .venv` first if it is absent. The CPU requirements file pins PyTorch and Gymnasium. Checkpoints capture the exact remaining runtime package versions and the SHA-256 hashes of the processed dataset, day index and system/scenario configuration.

```powershell
$AemPython = ".\.venv\Scripts\python.exe"
& $AemPython -m pip install -r requirements-rl.txt
& $AemPython -m pytest -q -ra
$AemRun = "artifacts/person2/reproduction"
& $AemPython scripts/person2/train_mappo.py --output $AemRun
& $AemPython scripts/person2/train_double_dqn.py --output $AemRun
& $AemPython scripts/person2/evaluate.py --output $AemRun
& $AemPython scripts/person2/compare_algorithms.py --output $AemRun
& $AemPython scripts/person2/audit_dispatch.py --output $AemRun
& $AemPython scripts/person2/generate_plots.py --output $AemRun
& $AemPython scripts/person2/generate_report.py --output $AemRun
& $AemPython scripts/person2/run_demo.py --checkpoint "$AemRun/checkpoints/mappo_seed17.pt"
& $AemPython scripts/person2/run_demo.py --checkpoint "$AemRun/checkpoints/double_dqn_seed17.pt"
```

Choose a fresh output path for each reproduction. The CLI defaults to `artifacts/person2/engineering_audit` and uses `engineering_audit/smoke` for quick training. The historical policy demo is available with `--historical`. `evaluate.py --checkpoints PATH` can score existing checkpoint files without retraining. Use `--seeds` to match alternate checkpoint seeds, and pass `--training-output` to aggregation or plotting when those logs live elsewhere.

Both algorithms use the same seasonal split, seven-day training cap, seed sequence, validation environments and logged reward definition. Only the train split supplies updates. Validation selects from four snapshots over the practical run. Test scoring uses the full 99-day held-out split per scenario. Relative differences are Double DQN minus MAPPO, paired by the same seed and scenario, and are descriptive for three runs. The physical audit uses seeded open-loop commands and no reward. The evaluation script also generates XAI CSVs and protocol metadata. The comparison script produces the machine-readable benchmark summary.

Checkpoints reproduce inference and record experiment provenance. Training reproducibility is verified by exact CPU weights on repeated short runs. Exact resume would require saved optimizer, replay, rollout and RNG state. CUDA is optional and was not part of the measured experiments.
