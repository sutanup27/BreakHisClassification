# Research experiment milestones

Progress and next actions: [milestone tracker](MILESTONE_TRACKER.md).
Milestone 1 development contract: [master spec and package tracker](../specs/m1/README.md).
Milestone 2 baseline/control contract: [master spec and package tracker](../specs/m2/README.md);
all five packages complete, including the updated baseline/control experiments.

Active implementation path, updated 12 December 2026. Use the five milestones
below for the current research project.

The research objective remains studying classification quality and efficiency
under pruning, including the proposed mechanism and appropriate controls.
This plan simplifies the workflow, not the scientific questions or evidence.

| Milestone | Deliverable | Current implementation status | Acceptance |
| --- | --- | --- | --- |
| 1. Reproducible experiment foundation | Config-driven runs, saved group-separated splits, leakage checks, histories, predictions, metrics and explicit resume | Complete; all five M1 packages reviewed | Repeatable setup/run/evaluate/compare workflow; scientific quality remains separate. |
| 2. Dense and conventional pruning baselines | Competitive dense model, conventional pruning, compact/scratch controls and matched training budgets | Complete; updated frozen parents, 36 controls and 66 CPU/GPU evaluation points | Establish the development-set detection/latency frontier and measured costs. |
| 3. Malignant-group vulnerability analysis (O1) | Controlled channel-removal probes, per-group damage and stability across fits | Complete exploratory pilot; 96 output-ablation probes, findings and limitations reported | Determine whether conventional importance hides concentrated malignant-group harm. |
| 4. Proposed method and decisive comparisons (O2) | Group-balanced vulnerability-aware pruning; selection-only, malignant-weighted and established competitors; targeted ablations | Complete bounded study; M4.1–M4.6 verified, 40 comparison cells and 10 recovery fits | No repeatable proposed-method advantage established; infeasibility and comparator adaptations reported. |
| 5. Final validation and reporting (O3) | Frozen final evaluation, paired uncertainty, repeated CPU/GPU timing, feasible robustness and research tables/plots | Complete single-split pilot; M5.1–M5.6 verified for 22 models and three timing sessions | Test metrics and uncertainty reported without retuning; no repeatable proposed-method advantage; extra folds/external replication not performed. |

## Immediate experiment checklist

- [x] Prepare/reuse the real dataset split and inspect class/group support (40X).
- [x] Run and inspect a real-data one-epoch baseline execution check (40X).
- [x] Run a sufficiently trained dense baseline; inspect convergence.
- [x] Run fixed pruning variants and an equal-total-budget dense control.
- [x] Repeat selected configurations with prespecified seeds.
- [x] Review paired development comparisons without tuning on the held-out test outcomes.
- [x] Implement/test the proposed research mechanism and necessary controls.
- [x] Add paired uncertainty, final plots and conclusions within measured evidence;
  assess existing seed/subgroup robustness. Additional folds and external
  replication are explicitly outside the completed single-split pilot scope.

Use [the experiment guide](../guides/EXPERIMENTS.md) and [config reference](../guides/EXPERIMENT_CONFIG.md).
M4 constrained search and development comparisons are complete; see the
[M4 results review](M4_RESULTS_REVIEW.md). [M5 final evaluation](M5_RESULTS_REVIEW.md)
is complete: the frozen test set has been evaluated, paired uncertainty and
three timing sessions audited, and the negative mechanism finding reported.
No configurations were replaced using test outcomes. Extra folds and external
replication remain unperformed; any future method development requires a new
evaluation design. Keep the workflow simple.

## Implementation verification

The generated-image workflow completed dense and channel-pruned/fine-tuned runs,
exported predictions and comparison JSON/CSV, and reproduced identical dense
weights for matching seeds. Its local summary is
`artifacts/simple-smoke-20261107T181341-f2a8/summary.json`.

The real `baseline-real-check-20261107` run also completed: 1,326 training images
in 57 filename groups, 332 validation images in 13 groups, and 303 test images
in 11 groups. It trained one epoch on the RTX 5070 Ti and evaluated/benchmarked
on CPU, saving the config, manifest, histories, predictions and metrics under
`artifacts/experiments/baseline-real-check-20261107/`. This is an execution check,
not evidence of convergence or final research performance. The example full
experiments remain prespecified; do not tune them using this test report.

Milestone 1 acceptance (8 November 2026): 135 CPU cases (133 passed, two CUDA-only
skips), fresh public CLI dense/mask/channel development and explicit final runs,
real failure/resume checks, phase comparisons without pixel access, compatibility
and documentation verified. Separate M1.4 CUDA checks passed all 23 focused cases.
See [M1.5 acceptance](../specs/m1/M1_5_INTEGRATION.md). The next work is milestone 2
baseline/control specifications and scientific runs, not more foundation gates.
