# M5 — final validation and reporting

Updated: 12 December 2026.

Each step must finish and its saved outputs pass verification before the next
step starts. The frozen plan is at
[`experiment/m5-final-20261207/plan.json`](../../../experiment/m5-final-20261207/plan.json).

Execution resumed on 12 December after verifying the original frozen bindings,
aligned saved inference and exports. M5.3 was recomputed successfully; six focused
M5 tests passed. The interrupted partial timing session is retained under
`interrupted/session1-20261207/`; all three reporting sessions completed in fresh
processes without mixing those old samples into a new session.

**M5.1–M5.6 are complete and verified for the frozen single-split pilot.**
See the [final results and conclusions](M5_RESULTS_REVIEW.md). All 132 CPU/GPU
profiles passed the independent raw-sample audit. The final test set has now been
evaluated and must not be treated as an untouched development resource.

- [x] **M5.1 — Freeze the evaluation matrix.** 22 models/configurations; four
  M4 dense parents, ten M4 recovery fits, two MobileNet compact architecture
  references and six fixed M2 controls. Checkpoint/configuration/source hashes,
  comparisons, threshold, analysis and hardware protocol locked before test inference.
- [x] **M5.2 — Final inference.** Identical 1,229 reserved images in 11 groups;
  saved aligned probabilities, metrics, per-magnification/subtype results and
  portable inference-only artifacts. Recompute metrics and verify exports.
- [x] **M5.3 — Uncertainty.** 5,000 paired class-stratified group bootstrap
  resamples; per-seed intervals and frozen comparisons. No independent seed pooling.
- [x] **M5.4 — Deployment measurements.** Three separately invoked randomized-order
  sessions; CPU/GPU batch-one timing, raw samples, p95, memory scope and a separate
  fixed four-image end-to-end workload. Audit every session.
- [x] **M5.5 — Feasible robustness.** Existing two-seed summaries, magnification
  and subtype support/errors; clearly record missing replication. No further
  training or configuration selection after test access.
- [x] **M5.6 — Final report.** Review O1–O3, save tables/plots/configuration and
  model paths, audit all steps and update the milestone tracker.

## Scope and interpretation

This is a single grouped BreaKHis holdout study. Additional folds, new training
seeds and an external dataset are not included; external generalization and
multi-fold out-of-fold results cannot be claimed. The available D-versus-B
comparison is ResNet18 seed 103 only. M2 scratch controls are contextual and do
not share every M4 topology. All final outcomes, including unfavorable ones,
remain saved. A completed experiment does not imply successful novelty.

## Commands

Use `.venv313` Python. Execute `python -B tools/run_m5.py --step N` for steps
1–3, then `--timing-session 1`, `--timing-session 2`, `--timing-session 3` in
separate sequential processes, followed by `--step 4`, `--step 5`, `--step 6`.
Run `python -B tools/run_m5.py --verify-only` after completion.

Status and logs are under `../experiment/m5-final-20261207/`. Successful steps
publish hashed records under `verification/M5_N.json`. Re-running step 2 reuses
verified saved predictions rather than choosing models again.
