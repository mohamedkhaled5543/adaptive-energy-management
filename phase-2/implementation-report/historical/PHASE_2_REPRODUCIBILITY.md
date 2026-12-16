# Phase 2 experiment reproducibility

## Frozen experiment

| Item | Recorded setting |
| --- | --- |
| Environment | Windows CPU, Python 3.13.14, PyTorch 2.12.1+cpu and Gymnasium 1.3.0 |
| Seeds and training budget | 17, 29 and 43, 32,768 environment transitions per seed per algorithm |
| Checkpoints | Six audited schema-2 snapshots under `artifacts/person2/engineering_audit/checkpoints`, selected using validation only |
| Training data | Seasonal training split, contiguous blocks capped at seven days; 25% synthetic outage augmentation |
| Validation | Normal and synthetic-outage validation blocks, compared every 8,192 steps |
| Evaluation | 99 held-out days, full valid contiguous blocks, idle reference and both algorithms |
| Provenance | Configurations, resolved reward, seeds, software versions, dataset/day-index and scenario/physics SHA-256 fingerprints embedded in checkpoints and evaluation protocol |

The closure audit loaded all six audited checkpoints and all six original Phase 2 checkpoints, and verified the audited input hashes. A fresh checkpoint-based replay matched both demo CSVs, 49 controller/scenario rows, 21 paired rows, the independent physical audit, the benchmark Markdown, and the saved optional explanation tables. No full retraining was needed for closure. The primary evidence is under `artifacts/person2/engineering_audit/`.

## Exact replay commands

From the project repository root with the processed data present, using PowerShell:

```powershell
$AemPy = ".\.venv\Scripts\python.exe"
& $AemPy -m pip install -r requirements-rl.txt
& $AemPy -m pytest -q -ra -W error
git diff --check

$Frozen = "artifacts/person2/engineering_audit"
$Replay = "artifacts/person2/phase2_replay"
& $AemPy -W error scripts/person2/evaluate.py --checkpoints "$Frozen/checkpoints" --output $Replay --seeds 17 29 43
& $AemPy -W error scripts/person2/compare_algorithms.py --output $Replay --training-output $Frozen
& $AemPy -W error scripts/person2/audit_dispatch.py --output $Replay
& $AemPy -W error scripts/person2/generate_report.py --output $Replay
& $AemPy -W error scripts/person2/generate_plots.py --output $Replay --training-output $Frozen
```

Use a fresh replay output path each time. The checkpoints contain inference state and metadata. To reproduce the full training sweep in a separate optional run:

```powershell
$AemPy = ".\.venv\Scripts\python.exe"
$Run = "artifacts/person2/phase2_retraining"
& $AemPy scripts/person2/train_mappo.py --config configs/person2/rl.yaml --reward configs/person2/reward.yaml --output $Run --seeds 17 29 43
& $AemPy scripts/person2/train_double_dqn.py --config configs/person2/rl.yaml --reward configs/person2/reward.yaml --output $Run --seeds 17 29 43
& $AemPy scripts/person2/evaluate.py --output $Run --seeds 17 29 43
& $AemPy scripts/person2/compare_algorithms.py --output $Run
```

Deterministic training is covered by the repeated short CPU tests. A full exact mid-run resume would also need optimizer, replay or rollout, and RNG states. Software versions and matching dataset/configuration fingerprints support reproducing the recorded CPU experiment.

[Run configuration](../../../configs/person2/rl.yaml) · [Reward configuration](../../../artifacts/phase3/improvement/final/mappo/seed59/reward.yaml) · [Recorded protocol with fingerprints](../../../artifacts/person2/final_optimization/evaluation/evaluation_protocol.json) · [Checkpoint loader](../../../src/aem/rl/checkpoints.py)
