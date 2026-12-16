# Phase 3 — Final Project Implementation, Final Report and Remaining Deliverables

Phase 3 completes and integrates the system, audits and fixes Phase 2, and
runs a validation-only improvement round. **The improved MAPPO is the final,
default MAPPO model; the original Phase 2 MAPPO is preserved only as a
historical baseline** for diagnosis and before/after comparison.

## What was wrong and what was fixed

- Original MAPPO barely learned: actor entropy stayed near maximum because
  one shared optimizer let the large critic loss dominate the shared
  gradient-clipping budget and starve the actors.
- Fix, selected on validation data only: separate actor/critic optimizers
  with per-group clipping, actor LR 1e-3, critic LR 3e-4, Huber critic
  loss, value weight 0.05, entropy 0.005, rollout 1024, 8 PPO epochs and
  50% synthetic-outage training augmentation.
- Also fixed: cross-platform checkpoint fingerprint hashing (Windows CRLF
  vs Linux LF), missing Phase 2 evaluation/XAI artifacts regenerated, and a
  causal heuristic baseline added. Full list:
  [audit and fixes](../reports/phase3/AUDIT_AND_FIXES.md).

## Final results (held-out test, 5 seeds per algorithm)

| Scenario | Improved MAPPO | Double DQN | Original MAPPO (historical) |
| --- | --- | --- | --- |
| Evening outage 17:00-21:00, unmet load | **1.04 kWh (99.6% served)** | 25.74 kWh (90.3%) | 143.81 kWh (45.9%) |
| Random outage start/duration, unmet load | **12.55 kWh (94.3% served)** | 19.33 kWh (91.2%) | 73.33 kWh (66.6%) |
| Connected days, net bill / CO2 | -69.92 EUR / **339.07 kg** | -51.73 EUR / 394.64 kg | **-88.03 EUR** / 373.31 kg |

The improved MAPPO trades a worse connected-day bill than the original for
much higher reliability and lower emissions. Test data was never used for
model or hyperparameter selection.

## Deliverables

| Official requirement | Where it is |
| --- | --- |
| Final implementation | [`src/aem/phase3/`](../src/aem/phase3), [`scripts/phase3/`](../scripts/phase3), [`tests/phase3/`](../tests/phase3) on top of the shared [`src/aem/`](../src/aem) |
| Final report | [Final report](../reports/phase3/FINAL_REPORT.md), [improvement report](../reports/phase3/improvement/IMPROVEMENT_REPORT.md), [experiment protocol](../reports/phase3/improvement/PROTOCOL.md) |
| Traceability to grading criteria | [Traceability matrix](../reports/phase3/TRACEABILITY_MATRIX.md) |
| Robustness (24 scenarios plus base), ablations, XAI, generalization | [`artifacts/phase3/improvement/`](../artifacts/phase3/improvement) |
| Demonstration | [Interactive dashboard](../artifacts/phase3/improvement/Phase3_Demo_Dashboard.html), [reproducibility and demo guide](../reports/phase3/REPRODUCIBILITY_AND_DEMO.md) |
| Submission packaging | `scripts/phase3/build_submission.py` builds the official Phase 1/2/3 folders and zip |

## Run the final system

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-rl.txt
PYTHONPATH=src .venv/bin/python -m pytest -q -ra -W error
.venv/bin/python scripts/phase3/run_final.py
```

## Contents of this folder

- `final-implementation/` — Phase 3 code (`src/aem/phase3`, improved
  `src/aem/rl`), `scripts/phase3/` and `tests/phase3/`.
- `final-report/` — final report, improvement report and protocol,
  traceability matrix, audit and reproducibility guide.
- `deliverables/` — robustness, ablation, XAI, generalization and final
  evaluation results, plus the interactive demo dashboard. Checkpoint
  binaries (`.pt`), figures (`.png`) and the final report PDF are in the
  submission package; GitHub copies here are the text deliverables.
