# Phase 2 implementation report

Phase 2 adds a cooperative Battery Agent and Grid Agent around the existing residential PV, battery and grid simulator. MAPPO and Independent Double DQN train directly in PyTorch. Both use the same action catalogue and objective. Evaluation covers learning behavior, held-out energy-system performance, and two explanations of trained decisions as requested in the engineering brief.

## Deliverables

| Area | Local entry point |
| --- | --- |
| Architecture and information flow | [Architecture](architecture.md), [agent roles](multi_agent_design.md), [state, action and reward](state_action_reward.md) |
| Learning algorithms | [MAPPO](mappo_documentation.md), [Independent Double DQN](double_dqn_documentation.md) |
| Recorded experiments | [Training](training_report.md), [evaluation](evaluation_report.md), [XAI](../../../reports/person2/xai_report.md) |
| Evidence and grading | [Testing](testing_report.md), [Phase 2 compliance matrix](phase2_completion_checklist.md) |
| Code and configuration | `src/aem/rl/`, `configs/person2/`, `scripts/person2/`, `tests/person2/`, `requirements-rl.txt` |
| Experimental outputs | `artifacts/person2/` |

## Run locally

From the project root in PowerShell, use the existing 64-bit Python 3.13.14 virtual environment.

```powershell
$AemPython = ".\.venv\Scripts\python.exe"
& $AemPython -m pip install -r requirements-rl.txt
& $AemPython -m pytest -q
& $AemPython scripts/person2/train_mappo.py --smoke
& $AemPython scripts/person2/train_double_dqn.py --smoke
& $AemPython scripts/person2/train_mappo.py
& $AemPython scripts/person2/train_double_dqn.py
& $AemPython scripts/person2/evaluate.py
& $AemPython scripts/person2/compare_algorithms.py
& $AemPython scripts/person2/generate_plots.py
& $AemPython scripts/person2/run_demo.py --algorithm mappo --seed 17
& $AemPython scripts/person2/run_demo.py --algorithm double_dqn --seed 17
```

The default demo walks a held-out block under the synthetic evening outage scenario and prints both agents' proposed decisions with applied power, SOC, grid flows, cost, emissions, unmet load and reward. `--all-hours` prints every row, and `--csv PATH` saves all rows. Training accepts overrides for seeds, step budget, device, configuration, reward and output directory. When using custom seed lists, pass the same `--seeds` to evaluation and keep algorithms' outputs under the same run directory. Checkpoints contain inference models and metadata. Exact resume requires external capture of the trainer, optimizer, replay and RNG states.

## Scope and integrity

Read the complete one-page root rubric `Reinforcement Learning Project- Grading Criteria.pdf`. The filename in this checkout has no `(3)` suffix. The separate Phase 2/3 submission document was absent from the local project. The brief supplied its XAI requirement. These deliverables cover Phase 2 and the two requested XAI methods.

All source, configuration, tests, reports and artifacts were added under Phase 2 paths, plus the root RL requirements file. Existing tracked files have no diff. Only read-only Git status and diff commands were used. External network traffic downloaded dependencies into the existing virtual environment. Work took place in the local repository.

Final Git status was `main...origin/main` with the pre-existing untracked grading PDF and newly added, untracked Phase 2 deliverables. The Person 1 simulator, physical models, data pipeline, original tests and reports have no tracked diff. The grading PDF's SHA-256 is `907488045FCF72AFB09B063AF8F84208DDB005F067E45C2291A702C7D61136AC`. No commit, staging, push, pull, fetch, remote change, or GitHub upload was performed.
