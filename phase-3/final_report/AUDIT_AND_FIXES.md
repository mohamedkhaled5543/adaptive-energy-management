# Audit Findings and Fixes — 14 December 2026

Scope: both repository branches (`main` = Person 1 data/simulator;
`phase2-gui-handoff` = Person 1 + Phase 2 RL, one commit ahead), all source code,
configs, tests, reports, checkpoints and artifacts, checked against the official
Phase 2 & 3 submission document and grading criteria. Work was done on the
`phase3-final-completion` branch; the original branches were preserved.

## What was already correct (verified, preserved)

- **Physics and accounting.** Battery SOC/power limits, efficiency, fade with retirement,
  no simultaneous charge/discharge, no battery export, provenance ledger
  (PV/grid/unknown), and per-step energy-balance assertion. Independent audit:
  28,524 hours, maximum residual 4.44e-15 kWh.
- **Causal observation boundary.** Agents cannot see current-hour PV/load/carbon;
  oracle leakage raises an error. Previous-hour signals and published prices only.
- **MAPPO implementation.** Decentralized categorical actors, centralized critic, GAE
  with terminal handling, per-actor clipped ratios, entropy, gradient clipping.
- **Independent Double DQN.** Online network selects, target network evaluates;
  separate pairs and optimizers per agent; shared-reward replay; target sync.
- **Training protocol.** 131,072 transitions × 3 seeds per algorithm, validation-only
  checkpoint selection, deterministic CPU training, input fingerprints in checkpoints.
- **Headline results.** Regenerating the benchmark from the handoff checkpoints
  reproduced the recorded numbers exactly (e.g. MAPPO base bill -88.03 EUR,
  Double DQN outage unmet 16.68 kWh, 93.73% served).

## Problems found and fixed

1. **Missing final artifacts (grade-critical).** The handoff branch contained training
   logs and GUI checkpoints but not the `final_optimization` evaluation, figures, XAI or
   verification folders that the README and Phase 2 reports link to — dozens of broken
   references. **Fix:** regenerated evaluation (12 scenarios × 3 seeds × 2 algorithms
   + idle + auto-backup), algorithm comparison, paired differences, physical audit,
   all figures, XAI tables, benchmark report and integration verification from the
   verified checkpoints.
2. **Cross-platform reproducibility bug.** Checkpoint input fingerprints hashed raw
   file bytes; configs checked out with CRLF on Windows hashed differently from LF on
   Linux, so evaluation of the final checkpoints failed on Linux with a misleading
   "configuration differs" error. **Fix:** fingerprints canonicalize line endings,
   legacy CRLF hashes still verify (`input_checksums_match`), configs pinned to LF in
   `.gitattributes`, regression test added.
3. **No transparent baselines.** Only idle and automatic backup existed, making learned
   performance hard to judge. **Fix:** causal heuristic baseline (same information as
   the agents) and a clearly labelled real-time self-consumption reference, evaluated
   on all 12 scenarios. This exposed an honest finding: learned policies under-cycle
   versus real-time control on connected days.
4. **XAI artifacts predated final checkpoints.** **Fix:** regenerated feature-importance
   and counterfactual XAI on the original Phase 2 checkpoints (133 counterfactual
   examples in that run; the improvement round later ran XAI on the final models,
   62 counterfactuals, seed 17 only) and added
   a third method — rule-based explanations of actual decisions with score margins.
5. **No integrated final system or demo.** **Fix:** `src/aem/phase3/` package,
   `scripts/phase3/run_final.py` one-command pipeline, interactive self-contained
   dashboard, paired bootstrap statistics, convergence/latency analysis.
6. **Documentation confusion.** Duplicate Phase 2 reports (final vs historical
   engineering-audit) with broken links to non-committed artifacts; README checkpoint
   paths wrong; Windows-only run commands. **Fix:** reports index marking canonical
   vs historical, README corrected with Linux + Windows commands.
7. **Submission not assembled.** **Fix:** `scripts/phase3/build_submission.py` builds
   the official Phase 1 / Phase 2 / Phase 3 folder structure and zip, including the
   final checkpoints and figures. Team information (six members, names, IDs, roles)
   is complete in `phase-1/TEAM_INFORMATION.md` and the Phase 1 report; uploading to
   Google Drive and submitting the link remain manual steps.

## Known weaknesses reported, not hidden

- The original MAPPO's validation curve is flat and its outage reliability is poor
  (45.9% served). The implementation is correct; the learned policy was weak. This
  was later diagnosed and fixed in the improvement round: the improved MAPPO
  (99.6% served, five seeds) is the final model, with the original preserved as a
  historical baseline. See `improvement/IMPROVEMENT_REPORT.md`.
- Learned causal policies cycle far less than the real-time self-consumption reference
  and therefore lose on connected-day bill/emissions to that reference.
- One household, synthetic fixed-schedule outages, three seeds, coarse actions,
  no forecasting, linear fade model. See final report §9.

## Verification performed

- 144 tests pass, warnings as errors.
- Six original checkpoints hash-verified against their manifest with input
  fingerprints verified; seven final checkpoints in `artifacts/phase3/final_checkpoints/`
  hash-verified against `CHECKPOINT_MANIFEST.csv` and load-tested.
- Smoke training of both algorithms; CLI demo; full Phase 3 pipeline rerun (~36 s).
- Phase 2 benchmark regenerated and matched recorded results exactly.
