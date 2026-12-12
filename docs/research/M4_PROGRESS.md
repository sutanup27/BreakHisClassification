# M4 — candidate method and decisive comparisons

Updated: 6 December 2026.

M4 bounded local study is complete. **M4.1-M4.6 and saved-result checks are verified.**
M3 did not establish persistent patient-specific damage after short recovery, so
the method remains a falsifiable candidate rather than a demonstrated improvement.

## Implementation path

- [x] **M4.1 — Comparison rules and physical candidates.** Freeze the starting
  protocol, implement dense-parent magnitude candidates and selection-score
  helpers, verify physical shapes/gradients and unchanged parents.
- [x] **M4.2 — Measured pilot and iterative support.** Implement repeated
  pruning of already narrow models, separate training scoring/adaptation images,
  implement gradient rankers, and measure candidate/adaptation cost. Reset every
  competing candidate to the same current model.
- [x] **M4.3 — Decisive comparisons.** Execute the variants below with equal
  candidate and recovery budgets. Compare actual CPU latency targets and profile
  CUDA separately; record when a target has no feasible model.
- [x] **M4.4 — Backbone and seed repeats.** Repeat the fixed comparison recipe
  on VGG/ResNet18 and seeds 102/103.
- [x] **M4.5 — Targeted ablations.** Group/image weighting, mean/mean-plus-tail,
  uniform/adaptive allocation and fixed/recomputed scores. Reuse identical
  candidates where only selection changes.
- [x] **M4.6 — Review and handoff.** Report measured benefits or negative
  findings, comparator fidelity and limitations; freeze choices for M5.

## Starting comparison contract

| Variant | Candidate mechanism | Selection |
| --- | --- | --- |
| A | Conventional magnitude pruning | Accuracy at a measured CPU latency target |
| B | Exactly the same candidates as A | Accuracy with sensitivity/specificity constraints |
| C | Simple malignant-weighted training-gradient ranking | Same constraints as B |
| D | Group-balanced mean malignant + worst-quarter malignant + mean benign signed loss damage | Lowest training damage among latency/quality-feasible candidates |
| E | Activation-Taylor/latency-aware reference | Same constraints as B; reference implementation/fidelity assessment pending |
| D_mean | Same candidates and rule as D, with the tail term removed | Same constraints as D |

The starting margins are a maximum **1 percentage point sensitivity loss** and
**2 percentage points specificity loss** relative to the corresponding parent.
The initial CPU speed target is at least 5%; additional 15%/25% targets require
the cost pilot. These are project choices, not guarantees. If nothing satisfies
the frozen constraints, record no feasible candidate rather than relaxing them.

The proposed damage score uses signed loss changes and fixed unit weights. It
does not divide by tiny latency differences. The planned pilot has eight
candidates per variant/parent, 16 short adaptation steps and ten full recovery
epochs. These experiments and their measured capacity checks are pending.

The Taylor paper and NetAdapt motivate the reference directions; the current
helpers are **not reproductions** of either complete algorithm. A faithful
class-aware comparator assessment remains part of M4 before any novelty claim.
Sources: [Taylor importance, CVPR 2019](https://openaccess.thecvf.com/content_CVPR_2019/html/Molchanov_Importance_Estimation_for_Neural_Network_Pruning_CVPR_2019_paper.html),
[NetAdapt, ECCV 2018](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Tien-Ju_Yang_NetAdapt_Platform-Aware_Neural_ECCV_2018_paper.php).

## M4.1 verification

- Five focused tests passed: constrained versus unconstrained selection,
  mean/tail isolation, infeasibility, nonfinite measurements, physical VGG
  shapes, residual dependencies, gradients and source preservation.
- Four actual frozen parents checked: VGG/ResNet18, seeds 102/103.
- **40 physical candidates** passed finite forward/backward checks: every VGG
  convolution and every ResNet dependency group, with 12.5% removal in one group.
- Every candidate had fewer physical parameters; source checkpoint hashes stayed
  unchanged. Checks used synthetic tensors and performed no real-image inference.

Outputs: [configuration](../../../experiment/m4-method-20261206/config.json),
[physical checks](../../../experiment/m4-method-20261206/physical_verification.json),
[verification record](../../../experiment/m4-method-20261206/verification/M4_1.json).

Reproduce with `python -B tools/prepare_m4.py`. Run the focused tests with
`python -B -m unittest discover -s tests -p test_m4_candidates.py`.
The reserved final test set remains untouched.

## Completed trained study

[M4 results review](M4_RESULTS_REVIEW.md) contains actual outcomes, infeasible targets, comparator adaptations and all limitations. Preparatory proposals above are superseded by the executed configuration linked in that report.
