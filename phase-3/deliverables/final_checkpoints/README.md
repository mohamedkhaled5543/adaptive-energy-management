# Final checkpoints

The five improved MAPPO checkpoints (seeds 17, 29, 43, 59, 71) are the final
MAPPO model; the two Independent Double DQN checkpoints (seeds 59, 71)
complete its five-seed set alongside the original seeds 17, 29, 43 in
`artifacts/person2/gui_handoff/checkpoints/`, which also holds the original
MAPPO checkpoints preserved as a historical baseline.

`CHECKPOINT_MANIFEST.csv` records each file's SHA-256, source training run
and validation selection score. Checkpoint binaries (`.pt`) are delivered in
the Phase 3 submission package (Google Drive); the GitHub text route cannot
carry binary files, so on GitHub this folder may show only the manifest and
this README.
