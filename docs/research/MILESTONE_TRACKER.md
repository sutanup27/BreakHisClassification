# Research milestone tracker

Updated: 12 December 2026.
Plan: [experiment roadmap](EXPERIMENT_ROADMAP.md).
Scientific objectives: [research guide](Breast_Histopathology_Pruning_End_to_End_Research_Guide.md).

This is the progress record for the five current milestones. Existing software
capabilities are not completed scientific experiments or established novelty.

| Milestone | Status | Already available | Completion target | Next action |
| --- | --- | --- | --- | --- |
| 1. Reproducible experiment foundation | Complete; M1.1-M1.5 reviewed | Existing workflow plus [master spec and package tracker](../specs/m1/README.md); validation-only development and exact epoch recovery | Verify the complete contract, including development/final isolation and reproducible recovery | Specify M3 vulnerability analysis |
| 2. Dense and conventional pruning baselines | Complete; updated parents, 36 controls and CPU/CUDA profiles verified | Real dense/compact parents, 36 matched controls, saved CPU frontier and M3 handoff | Retained dense parents above 90%; complete matched controls and M3 handoff | Reuse frozen parents and controls for M4 |
| 3. Malignant-group vulnerability analysis (O1) | Complete exploratory pilot; M3.1-M3.7 verified | Four frozen parents, 96 probes, group damage, ranking/seed/magnification analysis and figures | Controlled pruning probes establish whether conventional importance misses repeatable malignant-group damage | Specify M4 with the weak post-recovery vulnerability evidence disclosed |
| 4. Proposed method and decisive comparisons (O2) | Complete bounded study; M4.1-M4.6 verified | 40 parent/variant cells, both backbones/seeds, matched budgets and verified CPU/CUDA profiles | Implement the candidate mechanism and isolate its benefit from selection rules, class weighting, topology and training budget | Freeze M5 final-evaluation choices |
| 5. Final validation and reporting (O3) | Complete single-split pilot; M5.1–M5.6 verified | 22 frozen models, 1,229 test images / 11 groups, paired uncertainty, three timing sessions, robustness review and final report | All frozen steps audited; additional folds/external replication not performed; no proposed-method superiority established | Review conclusions; any new method study requires a new evaluation design |

## Current step

**M1–M5 are complete within the declared single-split pilot scope. All M5 steps and 132 raw CPU/GPU profiles passed verification. Read the [final M5 report](M5_RESULTS_REVIEW.md). The test set has been evaluated; no test-driven retuning was performed.**

The retained pretrained parents exceed 90% validation image accuracy. The completed
retained-parent study verifies all 36 required controls across both architectures,
five parent/reference runs and 65 saved evaluation points with CPU and CUDA profiles.
[The M2 review](M2_RESULTS_REVIEW.md) covers class rates, learning curves, seed
variation, the CPU frontier and cost accounting. The study's development/m3_handoff.json
contains hashed checkpoints, predictions, selected channels, topology and costs.
VGG and MobileNet specificity remains below 80% and is reported in the review.
Final test evaluation and repeated-session timing are now complete in M5.

Earlier entries below retain chronological implementation evidence.

## Existing verification

- The final M1 CPU suite ran 135 cases (133 passed, 2 CUDA-only skips). Four new
  integration cases and a retained public dense/mask/channel workflow passed,
  including actual CLI failures/resumes and unavailable-role files. See M1.5.
- M1.4 separately passed all 23 focused cases in the CUDA environment, including
  actual CUDA-fit/CPU-final portability and synchronized CUDA timing.
- The generated-image workflow completed dense and channel-pruned/fine-tuned
  runs, exported results and reproduced dense weights for matching seeds.
- The one-epoch real-data run `baseline-real-check-20261107` completed on 40X
  data with GPU training and CPU evaluation. It is an execution check, not a
  converged baseline or evidence of the proposed method's benefit.
- Real baseline/control comparisons are now available through M2.5. Vulnerability
  experiments, the proposed method, uncertainty analysis and final conclusions remain pending.

## Progress updates

Use `Not started -> In progress -> Tests passed -> Complete`.
For an experiment milestone, tests alone are insufficient: its declared
scientific experiment outputs and analysis must also exist before completion.
Record a concise summary of actual work, test/experiment results and remaining
gaps here; link detailed checklist specs and ordinary run outputs when available.
Keep this tracker and each milestone's package checklist consistent.

| Date | Update | Evidence/result |
| --- | --- | --- |
| 8 November 2026 | Established the five-milestone tracker and recorded existing capabilities | 63 active CPU tests passed; synthetic workflow and one-epoch real-data execution check available; no research novelty claimed |
| 8 November 2026 | Re-specified milestone 1 against the current code and research plan | Master, five checklist packages and alignment review; 17 requirements/25 planned acceptance cases; no new code implementation or model fitting |
| 8 November 2026 | Implemented/reviewed M1.1 config, storage and run identity | 77 CPU tests passed; real config preparation/revalidation succeeded without fitting or inference; next M1.2 |
| 8 November 2026 | Implemented/reviewed M1.2 full-source split validation and requested-role loaders | 92 CPU tests passed; 15 new role/leakage tests; real preparation/revalidation passed without fitting; next M1.3 |
| 8 November 2026 | Implemented/reviewed M1.3 development execution and committed-epoch recovery | 108 CPU tests passed; fresh-process VGG dense/channel development and seed reproduction passed; no automatic test inference; next M1.4 |
| 8 November 2026 | Implemented/reviewed M1.4 bound final inference, prediction attribution and saved phase comparisons | CPU: 129 passed/2 CUDA-only skips; CUDA: 23 passed; fresh-process VGG dense/channel both phases and JSON/CSV comparisons passed; next M1.5 |
| 8 November 2026 | Completed/reviewed M1.5 and Milestone 1 | 135 CPU cases: 133 passed/2 CUDA-only skips; public dense/mask/channel both phases, comparisons and real retries passed; legacy records unchanged; docs/help/links/HTML verified; next milestone 2 specs |
| 8 November 2026 | Specified M2 dense/conventional baseline/control milestone | Master, five ordered checklist packages, tracker and alignment review; 15 requirements/22 planned acceptance cases; no implementation/fitting; next M2.1 |
| 8 November 2026 | Implemented/reviewed M2.1 study preparation, matrix and capacity planning | 20 focused tests passed; full CPU suite 153 passed/2 CUDA-only skips; real metadata-only preparation and hashes verified; non-runnable drafts only, no M2 scientific fitting; next M2.2 |
| 8 November 2026 | Implemented/reviewed M2.2 initialization, immutable parent reuse and compact model | CPU 171 passed/3 CUDA-only skips; CUDA 19 focused cases passed; public generated VGG/continuation/scratch/compact both phases passed; no real-data fits; next M2.3 |

| 8 November 2026 | Implemented/reviewed M2.3 conventional pruning controls | CPU 181 passed/4 CUDA-only skips; CUDA 11 focused passed; public six-control development/final smoke passed; no real fitting; next M2.4 |


M2.3 adds matched-width L1/random channel selection, shared-parent mask/channel
recovery and honest saved epoch accounting. Tests cover immutable parents, fresh
optimizers, exact child recovery, role isolation, tampering and CUDA-to-CPU final.
These are software checks; scientific baseline runs and cost/frontier review remain
pending. See [M2.3 evidence](../specs/m2/M2_3_PRUNING_CONTROLS.md#progress-evidence).


### Requested ResNet18 extension

[Full dependency-aware ResNet18 pruning](../specs/m2/RESNET18_CHANNEL_PRUNING_SPEC.md)
is specified as M2.3-R: R1-R5 implementation packages and T01-T20 acceptance checks.
Status: software implemented/reviewed. All 16 focused CUDA cases and generated
public control phases passed; see the spec for CPU regression evidence. Next:
M2.4 measured pilot/matrix execution using the explicit study schema-2 revision. Completed VGG M2.3 acceptance is unchanged. No real-data ResNet
physical-pruning training/results are claimed.


M2.3-R final software verification: full CPU suite 201 cases (195 passed, six
CUDA-only skips; 280.079s), all 16 focused CUDA cases passed (52.958s), public
fresh-process parent/control development and final passed, expanded study metadata
preparation verified. Real ResNet scientific fitting and cost/frontier work remain
pending; next M2.4. Details and logs are linked in the ResNet spec.


### M2.4 actual study started

The public study executor and accounting/retry/report software are tested: full
CPU 206 cases (200 passed/six CUDA-only skips), five focused executor cases passed
in CUDA runtime, plus saved-only frontier/accounting checks. Real-data study
`m2-real-resnet-20261108` is in progress on RTX 5070 Ti: six one-epoch 40X/pooled
pilots, then measured-capacity-gated dense parents/controls. Study artifacts hold
the authoritative execution/live status; this tracker does not claim completed
scientific fitting. Eight continuous hours per session, rest before continuation;
provisional total 24h/50 jobs. M2.5 quality/frontier review still remains.


M2.4 pilot update: all six real-data 40X/pooled cells and CPU/CUDA profiles
completed. One-epoch validation image accuracy (40X / pooled): VGG 79.22% / 85.78%,
ResNet18 75.90% / 74.74%, MobileNet 63.55% / 62.25%. These are preliminary pilots.
Conservative maximum study cost ~18.16h exceeded provisional 16h; a recorded
pre-main resource-only revision allocated 24h across three eight-hour sessions,
preserving jobs/configs/completed pilots. Capacity passed and pooled B=20 VGG main
training started. Required matrix and scientific quality acceptance remain pending.


### 9 November: requested model-specific training revision

The earlier fixed-recipe queue is paused cleanly; its results remain a separate
reference cohort. [Model-specific recipes](M2_TRAINING_RECIPES.md) are registered
and running under `m2-model-tuning-20261109`: different Adam/SGD learning rates,
regularization and 30-50 epoch allowances, at most two new trials per family,
validation-only quality/curve screening and explicit selected-config tracking.
The revised control cohort retains all ratios and repeat seeds with shared F=10
within each family; scratch receives selected B+F. Conservative maximum ~29.2h,
allocation ceiling 48h with eight-hour continuous sessions and rest between them.
Scientific M2.4 completion remains pending actual revised fits and quality review.
Configuration tracker HTML/CSV links are available from the results dashboard.

<!-- M2_RECIPE_EXECUTION_STATUS -->

## Automated model-specific M2.4 execution audit

30 November 2026 02:32 IST. **Execution complete; M2.5 quality/frontier review complete.**

36 / 36 required matched control cases verified, with selected primary parents and repeat-parent lineage. Primary screening checks passed: True. Unknown cost records: 0. This records real validation-only execution, not test generalization or research superiority. Source: `artifacts/baselines/m2-retained-parent-controls-20261129/development/completion.json`.

<!-- END_M2_RECIPE_EXECUTION_STATUS -->


### M2.5 completed — 9 November 2026

Saved-only review verifies immutable artifacts, shared parents, recipes, data and
measurement invariants. Three-objective CPU frontiers retain ties, slowdowns,
pre/post-recovery points and explicit contextual family comparisons. All 36
required controls are covered; 48 completed/reused runs yield 72 evaluation points.
Learning losses, baseline strength, seed repeats and negative outcomes are reviewed.
M3 handoff contains hashed parent/prediction/topology/cost records and selected
channel indices. All three selected parents reconstructed successfully with 1,322
validation predictions each.

Validation: 227 regression tests passed (370.780s), four focused M2.5 cases passed,
real saved-only fit/model/forward/pixel tripwires passed, and public fresh-process
VGG/compact/L1/random/mask/scratch/continuation development/final checks passed.
Logs: `artifacts/m2-5-regression.log`, `m2-5-saved-only.log`,
`m2-5-handoff.log`, `m2-5-public-controls.log`.

Scope: finite-recipe, validation-only, CPU-primary baseline study. Full revised GPU
frontier, final held-out conclusions, repeated timing uncertainty and O1/O2/O3
findings are not claimed. Next: M3 specifications and perturbation experiments.


## Retained-parent control study — 29 November 2026

The three retained pretrained baselines are frozen. Study m2-retained-parent-controls-20261129 executes 36 required pruning/scratch/continuation cases and two repeat parents. VGG uses primary seed 102 and ResNet18 uses primary seed 103, preserving the retained checkpoints. The other seed repeats 50% pruning. Recovery is 10 epochs; scratch uses the baseline allowance plus 10. Separate CPU and CUDA profiles and the saved quality/frontier/M3-handoff review complete this M2 extension.


## Retained-parent M2 completion

The retained pretrained parents and all 36 matched controls completed. Primary seeds are VGG 102 and ResNet18 103; the other seed repeats the 50% setting. The study uses F=10 recovery and B+F scratch training. Saved CPU frontiers, separate CUDA profiles, curve/seed review and hashed M3 handoff are verified. All three selected dense baselines exceed 90% validation image accuracy. VGG and MobileNet specificity remains below 80% and is recorded as a limitation. Final test evaluation and uncertainty analysis remain M5. Evidence is in artifacts/baselines/m2-retained-parent-controls-20261129/development/m2_review_completion.json.

## Updated baseline confirmation and control rerun

Updated-parent controls completed. M3 vulnerability analysis is next. Evidence: D:\Sutanu_WorkSpace\BreakHis\BreakHisClassification\artifacts\baselines\m2-updated-controls-20261201\development\m2_review_completion.json

## M3 sequential execution

M3.1 verified on 6 December 2026: four parent checkpoints, two seeds, no cross-split group overlap, 96 bounded probes. Five focused analysis/masking tests passed. Live step verification and outputs: `../../experiment/m3-vulnerability-20261206` relative to the codebase root. Output ablations are exploratory vulnerability probes, not physically compacted deployment models.

M3 completion, 6 December 2026: all seven output-hash checks passed, seven focused tests passed, figures rendered and inspected. [M3 results review](M3_RESULTS_REVIEW.md) records the limited/negative finding and M4 handoff.

## M4 implementation

M4.1 verified on 6 December 2026. [M4 progress and comparison rules](M4_PROGRESS.md) records the remaining packages, implementation limits, and experiment outputs. The M3 finding remains limited; method superiority is not presumed.

## Full M4 study execution

Outputs and live status are under `D:/Sutanu_WorkSpace/BreakHis/experiment/m4-comparison-20261206`. The measured first search pilot completed eight candidates in 22.73 seconds. Training calibration (455 images) and adaptation (454 images) are disjoint subsets of the training split; validation has 1,322 images. Fourteen focused tests passed, including CUDA interrupted-versus-uninterrupted recovery equivalence. No infeasible constrained shortlist is silently converted to an accuracy-only choice. Final M4 completion remains pending.
