# Requirements Traceability Matrix — All Phases

Official sources: *Reinforcement Learning (RL) Project – Phase 2 & 3 Submission* and
*Reinforcement Learning Project Grading Criteria* (Phase 1: 2 marks, Phase 2: 3 marks,
Phase 3: 5 marks). Status key: **Verified** = implemented and checked with evidence on
14 Dec 2026; **Implemented** = present in code/artifacts; **Partial** = gap stated.

| Requirement | Phase | Official source | Existing implementation | Problem/Gap found | Action taken | Verification evidence |
| --- | --- | --- | --- | --- | --- | --- |
| Problem statement and identification | 1 (0.5) | Grading criteria | Phase 1 report §1 | None | Retained | Phase 1 report; final report §1 |
| Project objectives and expected outcomes | 1 (0.5) | Grading criteria | Phase 1 report §2, §6 | None | Retained | Phase 1 report; final report §1 |
| Role of RL explained | 1 (0.5) | Grading criteria | Phase 1 report §3.1 | None | Retained | Phase 1 report; final report §3 |
| Roles of MAS and XAI explained | 1 (0.5) | Grading criteria | Phase 1 report §3.2–3.3 | None | Retained | Phase 1 report; final report §2, §6 |
| At least two intelligent agents | 2 (0.5) / 3 (0.5) | Phase 2 doc §A; grading | Battery Agent (5 setpoints), Grid Agent (8 permission combinations) in `src/aem/rl/actions.py`, separate networks per algorithm | Grid choices have no physical effect during outages (by physics, documented) | Verified interaction tests; documented in final report §2 | `tests/person2/test_environment.py`, `test_outage_control.py`; demo traces show joint actions |
| Agent roles, state/action/reward defined | 2 (0.5) | Phase 2 doc §A | `observations.py` (18/15/19-feature causal views), `actions.py`, `rewards.py` + `configs/person2/reward.yaml` | None | Documented state/action/reward in final report §2 | Tests for action signs, catalogue, observation bounds and causal masking |
| Agent interaction / cooperation demonstrated | 2 (0.5) / 3 (0.5) | Phase 2 doc §A; grading | Joint decoding in `environment.py`; shared cooperative reward | None | Demo dashboard + CLI demo show joint decisions hourly | `artifacts/phase3/demo/`; `scripts/person2/run_demo.py` rerun |
| First RL algorithm implemented | 2 (0.5) / 3 (0.5) | Phase 2 doc §B; grading | MAPPO with centralized critic, GAE, clipped per-actor ratios (`algorithms/mappo.py`) | Weak learned reliability; flat validation curve | Reported honestly with convergence analysis; implementation verified by unit tests and smoke training | `tests/person2/test_algorithms.py`; convergence summary; smoke run 1,024 steps |
| Second RL algorithm implemented | 2 (0.5) / 3 (0.5) | Phase 2 doc §B; grading | Independent Double DQN, online-select/target-evaluate (`algorithms/double_dqn.py`) | None | Verified; strong reliability-first comparator (final model is the improved MAPPO) | Algorithm tests; validation improvement +0.36…+0.70 per seed |
| Comparison of the two RL techniques | 2 §B / 3 (0.5) | Phase 2 doc; grading | Phase 2 benchmark tables | Final-optimization evaluation/figures missing from handoff branch (broken links) | Regenerated evaluation, comparison, plots, benchmark report from handoff checkpoints; added paired bootstrap CIs | Reproduced headline numbers exactly; `artifacts/phase3/evaluation/paired_bootstrap.csv` |
| At least two evaluation methods with quantitative results | 2 (0.5) / 3 (0.5+0.5) | Phase 2 doc §C; grading | KPI benchmark over 12 scenarios; paired seed comparison | No transparent non-learning baselines beyond idle/auto-backup | Added causal heuristic + labelled real-time self-consumption baselines; convergence/latency analysis (4 methods total) | `artifacts/phase3/evaluation/final_comparison.csv`; final report §4–5 |
| Results analysis and interpretation | 3 (0.5) | Grading criteria | Phase 2 results report | Self-consumption gap and MAPPO weakness needed explicit interpretation | Final report §5 interprets trade-offs, paired CIs, robustness and under-cycling finding | Final report §5 |
| At least two XAI methods implemented | 2 §D / 3 (0.5) | Phase 2 doc; grading | Feature-group substitution + counterfactual search (`src/aem/rl/xai.py`) | XAI artifacts in repo predated final checkpoints | Regenerated XAI on the original checkpoints (133 counterfactuals in that run; 111 in the Phase 2 run and 62 in the improvement round on the final models, seed 17 only); added third method: rule-based explanations | `artifacts/person2/final_optimization/xai/`; `artifacts/phase3/xai/` |
| XAI explains actual agent decisions | 3 (0.5) | Grading criteria | Explanations computed on greedy held-out trajectories | None | 18 rule-based worked examples from demo week; dashboard shows explanations | `rule_based_examples.json`; demo dashboard |
| Final system completion and functionality | 3 (1.0) | Grading criteria | Simulator + env + agents + algorithms + evaluation | Missing final artifacts; CRLF fingerprint bug blocked Linux evaluation | Regenerated artifacts; fixed fingerprint canonicalization + legacy-hash acceptance + LF pinning | 144 tests pass; checkpoint hash verification; `verification.json` |
| Integration of all components | 3 (0.25) | Grading criteria | Separate person1/person2 pieces | No single final entry point | `scripts/phase3/run_final.py` regenerates all Phase 3 outputs in ~36 s; dashboard integrates results, traces, explanations | Pipeline rerun end-to-end |
| Implementation report (overview, architecture, agents, RL, evaluation, XAI, progress) | 2 deliverable | Phase 2 doc §2 | `reports/person2/PHASE2_FINAL_REPORT.md` | Duplicate historical reports with broken links could confuse grading | Added `reports/INDEX.md` marking canonical vs historical; final report covers all headings | Reports index; final report |
| Organized source code + run instructions + dependencies | 2/3 deliverable (0.25) | Phase 2 doc §2; grading | `src/`, `configs/`, `scripts/`, `requirements*.txt` | README pointed at missing checkpoint paths; Windows-only commands | README updated with correct paths and Linux+Windows commands | README rerun commands verified on Linux |
| Experimental results: tables, graphs, interaction evidence, XAI examples | 2 deliverable | Phase 2 doc §2 | Training logs, some figures | Evaluation/figures/xai folders absent from branch | Regenerated all; added Phase 3 figures | `artifacts/person2/final_optimization/{evaluation,figures,xai}`; `artifacts/phase3/figures/` |
| Working demonstration of agents, RL, evaluation, XAI | 2 deliverable | Phase 2 doc §2 | CLI demo script | No integrated visual demo | Self-contained interactive dashboard + CLI demo verified | `artifacts/phase3/demo/index.html`; demo traces CSV |
| Submission: one Drive link, Phase 1/2/3 folders | Submission | Phase 2 doc §5 | Assembled package | Drive upload and form submission are manual steps | `scripts/phase3/build_submission.py` assembles the three folders + zip, including final checkpoints and figures; team information complete in `phase-1/TEAM_INFORMATION.md` and the Phase 1 report | Submission package verified programmatically; Drive link to be submitted by the team |
| Remaining work / limitations honesty | 2/3 | Phase 2 doc §2 | Limitations report | — | Final report §9 | Final report |

## Ambiguity recorded

The uploaded Phase 2 & 3 document contains no separate detailed Phase 3 technical
specification beyond “Final Project Implementation, Final Report, and Remaining
Deliverables” in the submission folders. Phase 3 scope was therefore taken from the
Phase 3 grading criteria (final system, integration, both agents, both algorithms with
comparison, two evaluation methods with analysis, two XAI methods on actual decisions,
final report and organized code) plus completion of Phase 1/2 commitments. No additional
requirements were invented.
