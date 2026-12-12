# M2 implementation tracker

**Current status: M2 complete for retained pretrained parents and matched controls.**
Earlier completion statements below describe the archived bounded study.
See [active improvement campaign](../../research/BASELINE_IMPROVEMENT.md).
The retained-parent controls, CPU/CUDA profiles, review and M3 handoff are complete.

Milestone: **Dense and conventional pruning baselines**.
Prepared: 8 November 2026. Master: [M2_SPEC.md](M2_SPEC.md).
Plan: [current roadmap](../../research/EXPERIMENT_ROADMAP.md).
Global progress: [milestone tracker](../../research/MILESTONE_TRACKER.md).
Assessment: [alignment review](ALIGNMENT_REVIEW.md).

**M2 complete: M2.1–M2.5 implemented and reviewed, including the real bounded
CPU-primary study.** All 36 controls verified. [Results and limitations](../../research/M2_RESULTS_REVIEW.md).
Final-test conclusions and the proposed research novelties remain later milestones.

Earlier narrative sections below retain chronological implementation evidence.

| Package | Purpose / completion target | Owns | Acceptance | Depends on | Implementation status | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| [M2.1 Matrix and recipes](M2_1_MATRIX_RECIPES.md) | Strict study compiler, frozen job graph and honest capacity accounting | M2-R01-M2-R03 | M2-T01-M2-T04 | M1 | Reviewed | 20 focused tests; CPU 153 passed/2 skipped; real metadata-only preparation |
| [M2.2 Initialization and models](M2_2_INITIALIZATION_MODELS.md) | Bound parent reuse, fresh continuation/scratch and compact model | M2-R04-M2-R06 | M2-T05-M2-T09 | M2.1 | Reviewed | CPU 171 passed/3 skipped; CUDA 19 focused cases passed; public initialization smoke passed |
| [M2.3 Pruning controls](M2_3_PRUNING_CONTROLS.md) | Matched-width random/L1 surgery, masks and fair recovery through phase artifacts | M2-R07-M2-R09 | M2-T10-M2-T13 | M2.1-M2.2 | Reviewed | 11 focused cases: CPU 10 passed/1 skipped; CUDA all passed; CPU 181 passed/4 skipped; public controls verified |
| [M2.4 Execution and budgets](M2_4_EXECUTION_BUDGETS.md) | Tested public executor, measured pilot and complete real core/repeat matrix | M2-R10-M2-R12 | M2-T14-M2-T18 | M2.1-M2.3 | Complete | 36/36 required controls and parent lineage verified |
| [M2.5 Frontier and handoff](M2_5_FRONTIER_HANDOFF.md) | Verified comparisons, baseline-strength review and M3 inputs | M2-R13-M2-R15 | M2-T19-M2-T22 | M2.4 executor for code; real runs for final review | Complete | 65 verified evaluation points with CPU/CUDA profiles, quality review and hashed M3 handoff; focused checks and saved-only tripwires passed |

## Implementation path

```text
matrix/recipes -> initialization/models -> pruning controls
             -> executor + report/integration software on fixtures
             -> 40X/pooled cost pilot -> real parent/control fits
             -> development frontier/quality review -> M3 handoff
```

Next: **M3 vulnerability-analysis specification and experiments.** M2 evidence is
recorded in [M2.5](M2_5_FRONTIER_HANDOFF.md) and the results review.

## Scope and decisions

Completed main task: pooled binary magnifications. Primary seeds are VGG 102 and
ResNet18 103, with the other seed repeating the 50% setting. Ranking seed is 202.
Three retained ImageNet-initialized parents and two repeat parents support 36
matched controls, with F=10 recovery and B+F scratch fitting. The 41 unique runs
produce 65 saved points with separately verified CPU/CUDA profiles. CPU is the
primary deployment measurement. See the master matrix and current results review.

M2.4 must measure costs and settle B/F/recipe/batch/profile/capacity before main
launch; no throughput or calendar guarantee is invented. Undertrained models or
missing controls leave empirical completion incomplete. Class weighting,
constrained selection, adaptive/class-aware competitors and the proposed mechanism
are M4; vulnerability measurements are M3; paired uncertainty and final study
replication/timing sessions are M5. No second dataset is mandatory here.

## Status and evidence

Package implementation: `Not started -> In progress -> Tests passed -> Reviewed`.
Track real experiment progress separately as `Not run / Partial / Complete` in
M2.4-M2.5 evidence sections. M2 is Complete only when all 15 requirements/22
acceptance cases and the real baseline/control review are satisfied. Update the
owning checklist, this tracker and the global tracker together. No mandatory
review owner, source archive or human approval gate is added.

Planning checks: sources/current CLI reviewed; master requirement/test ownership,
package dependencies, links and policy/budget consistency checked. Preparation is now implemented; remaining execution commands are labeled
proposed. Planning-document acceptance did not execute experiments. M2.1 now
has software/test evidence; real pilot/fitting/frontier work remains pending.

## M2.1 implemented behavior

Run `python run_baselines.py --study configs/baselines/m2_study.json --stage prepare`.
The default plan contains 22 required, three optional recipe and six pilot fits;
maximum 31 before replay overhead. Every generated config is a non-runnable draft
with explicit bindings. Missing test pixels do not block metadata preparation;
missing train/validation support or unsafe/occupied outputs refuse. Cost capacity
and execution support remain separate: no study execution is enabled yet.
See M2.1 and the [user guide](../../guides/EXPERIMENTS.md#m21-prepare-a-baseline-study-without-fitting)
for output paths, current limits and review evidence. Final CPU suite: 155 cases
(153 passed, two CUDA-only skips), log `artifacts/m2-1-regression-reviewed.log`.

## M2.2 implemented behavior

Experiment config-2 standard/compact, fresh continuation and fresh narrow scratch
now run through the existing development/resume/final entry points. Parent lineage
is immutable and distinct from exact child resume; no fake parent optimizer or
child train history is created. Parent pruning is now implemented in M2.3;
control-comparison extensions wait for M2.5. See the M2.2 checklist for 174-case
CPU regression, 19-case CUDA and fresh-process public execution evidence.


## M2.3 implemented behavior

Shared-parent L1/random channels and L1 masks now execute fresh F recovery and
explicit final with immutable parent references. Local random selection preserves
fitting RNG and matches L1 widths. Saved budgets distinguish parent work, child
fitting and scratch topology discovery. CPU regression: 185 cases, 181 passed/four
CUDA-only skips (226.692s); focused CUDA: all 11 passed (14.416s). Public generated
parent plus six control development/final workflows passed. Detailed commands/logs
are listed in the M2.3 checklist. Next M2.4; real studies remain unrun.


## Requested architecture extension: M2.3-R

The [ResNet18 full dependency-aware pruning spec](RESNET18_CHANNEL_PRUNING_SPEC.md)
adds coordinated residual-stage, hidden-channel, projection and classifier surgery.
Its five ordered implementation packages R1-R5 and 20 acceptance tests T01-T20
are **implemented and reviewed**. Full stage/hidden/projection/classifier surgery,
L1/random ranking, checkpoints, fresh scratch/recovery and explicit final are
verified. The opt-in study schema-2 example adds ResNet controls to the M2.4 matrix.
Measured fitting/budget and quality review remain pending. Existing VGG configs and completed evidence remain unchanged.


ResNet acceptance evidence: CPU 195 passed/six CUDA-only skips; focused CUDA all
16 passed. Public generated-image parent plus six control development/final flows
and real metadata-only study preparation passed. New plan maximum: 50 prospective
fits; no real scientific fitting or throughput claim. See the extension spec.


## M2.4 active real study

Executor implementation is tested (CPU 200 passed/six skips; five focused executor
cases also passed in the CUDA runtime). Actual study `m2-real-resnet-20261108`
runs real 40X/pooled pilots before capacity-certified parents and controls.
Checkpoint locations and the frozen phase workflow are unchanged. Eight-hour
continuous sessions are resumable after rest; provisional total allocation is three
sessions (24h), with 50 maximum planned fits. See the M2.4 evidence/status section.
Scientific completion remains pending while the matrix and quality review run.


Active 9 November revision: [model-specific recipes and tracking](../../research/M2_TRAINING_RECIPES.md).
The previous fixed-recipe queue is paused at a clean boundary. New Adam/SGD/LR/
epoch candidates, preserved references, explicit chosen recipes and full F=10
matched controls run under a rest-aware campaign. Search/control coverage and
quality are separate; scientific completion has not yet been declared.

<!-- M2_RECIPE_EXECUTION_STATUS -->

## Automated model-specific M2.4 execution audit

30 November 2026 02:32 IST. **Execution complete; M2.5 quality/frontier review complete.**

36 / 36 required matched control cases verified, with selected primary parents and repeat-parent lineage. Primary screening checks passed: True. Unknown cost records: 0. This records real validation-only execution, not test generalization or research superiority. Source: `artifacts/baselines/m2-retained-parent-controls-20261129/development/completion.json`.

<!-- END_M2_RECIPE_EXECUTION_STATUS -->


M2.5 final evidence: `development/m2_review_completion.json` binds all review outputs.
CPU is primary; all 65 evaluation points now have separately bound CUDA profiles. M5 owns final
test/paired uncertainty/repeated timing. No proposed-method superiority is claimed.


## Retained-parent M2 completion

The retained pretrained parents and all 36 matched controls completed. Primary seeds are VGG 102 and ResNet18 103; the other seed repeats the 50% setting. The study uses F=10 recovery and B+F scratch training. Saved CPU frontiers, separate CUDA profiles, curve/seed review and hashed M3 handoff are verified. All three selected dense baselines exceed 90% validation image accuracy. VGG and MobileNet specificity remains below 80% and is recorded as a limitation. Final test evaluation and uncertainty analysis remain M5. Evidence is in artifacts/baselines/m2-retained-parent-controls-20261129/development/m2_review_completion.json.
