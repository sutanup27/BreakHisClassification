# M4 — trained candidate-method comparisons

Completed 40 parent/variant cells, 36 searches, 120 unique short-adaptation candidates and 10 full-recovery fits.

All results are development/validation results. CPU and GPU timings are separate. The final test remains untouched.

| Model | Seed | Variant | Accuracy | Group sensitivity | Group specificity | CPU median | GPU median | CPU speedup | Meets 5% target + applicable constraints |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| resnet18 | 102 | A — Magnitude / accuracy selection | 91.53% | 100.00% | 100.00% | 19.15 ms | 1.56 ms | 70.6% | True |
| resnet18 | 102 | B — Magnitude / constrained selection | 93.65% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| resnet18 | 102 | C — Malignant-weighted gate Taylor | 93.65% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| resnet18 | 102 | D — Group mean + tail candidate | 93.65% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| resnet18 | 102 | E — Gate Taylor / latency adaptation | 93.65% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| resnet18 | 102 | F — CATRO trace / latency adaptation | 93.65% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| resnet18 | 102 | D_mean — Group mean without tail | 93.65% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| resnet18 | 102 | D_image — Image-weighted mean + tail | 93.65% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| resnet18 | 102 | D_uniform — Uniform allocation | 93.65% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| resnet18 | 102 | D_fixed — Fixed initial channel ranking | 93.65% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| resnet18 | 103 | A — Magnitude / accuracy selection | 92.36% | 100.00% | 100.00% | 19.25 ms | 3.16 ms | 70.6% | True |
| resnet18 | 103 | B — Magnitude / constrained selection | 92.36% | 100.00% | 100.00% | 19.36 ms | 1.58 ms | 70.4% | True |
| resnet18 | 103 | C — Malignant-weighted gate Taylor | 92.59% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| resnet18 | 103 | D — Group mean + tail candidate | 92.36% | 100.00% | 100.00% | 19.30 ms | 2.76 ms | 70.5% | True |
| resnet18 | 103 | E — Gate Taylor / latency adaptation | 92.59% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| resnet18 | 103 | F — CATRO trace / latency adaptation | 92.59% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| resnet18 | 103 | D_mean — Group mean without tail | 92.36% | 100.00% | 100.00% | 19.37 ms | 1.54 ms | 70.4% | True |
| resnet18 | 103 | D_image — Image-weighted mean + tail | 92.36% | 100.00% | 100.00% | 19.36 ms | 1.56 ms | 70.4% | True |
| resnet18 | 103 | D_uniform — Uniform allocation | 92.59% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| resnet18 | 103 | D_fixed — Fixed initial channel ranking | 92.36% | 100.00% | 100.00% | 19.29 ms | 1.55 ms | 70.5% | True |
| vgg | 102 | A — Magnitude / accuracy selection | 92.36% | 100.00% | 100.00% | 211.51 ms | 1.93 ms | 10.3% | True |
| vgg | 102 | B — Magnitude / constrained selection | 92.06% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| vgg | 102 | C — Malignant-weighted gate Taylor | 92.06% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| vgg | 102 | D — Group mean + tail candidate | 92.06% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| vgg | 102 | E — Gate Taylor / latency adaptation | 92.06% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| vgg | 102 | F — CATRO trace / latency adaptation | 91.45% | 100.00% | 100.00% | 209.60 ms | 1.95 ms | 11.1% | True |
| vgg | 102 | D_mean — Group mean without tail | 92.06% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| vgg | 102 | D_image — Image-weighted mean + tail | 92.06% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| vgg | 102 | D_uniform — Uniform allocation | 92.06% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| vgg | 102 | D_fixed — Fixed initial channel ranking | 92.06% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| vgg | 103 | A — Magnitude / accuracy selection | 91.60% | 100.00% | 100.00% | 220.71 ms | 1.94 ms | 5.9% | True |
| vgg | 103 | B — Magnitude / constrained selection | 93.57% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| vgg | 103 | C — Malignant-weighted gate Taylor | 93.57% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| vgg | 103 | D — Group mean + tail candidate | 93.57% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| vgg | 103 | E — Gate Taylor / latency adaptation | 93.57% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| vgg | 103 | F — CATRO trace / latency adaptation | 93.57% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| vgg | 103 | D_mean — Group mean without tail | 93.57% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| vgg | 103 | D_image — Image-weighted mean + tail | 93.57% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| vgg | 103 | D_uniform — Uniform allocation | 93.57% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |
| vgg | 103 | D_fixed — Fixed initial channel ranking | 93.57% | 100.00% | 100.00% | Dense retained | Dense retained | 0.0% | False |

## Interpretation

At the 5% CPU target, 1 proposed-versus-main-comparator cells are jointly feasible; 0 show a positive group-sensitivity difference without a group-specificity loss. These are descriptive counts, not independent statistical tests.
A lack of repeatable incremental benefit is a negative finding. Group-level ties do not imply identical image accuracy or loss. Inspect both seeds, both backbones, achieved latency, and the ablations before making a mechanism claim.

## Comparator fidelity

E preserves the squared post-BN gate Taylor expression and averages scores across training minibatches. It uses dependency-group gates and bounded latency-driven allocation, omitting the original cross-iteration EMA. F preserves CATRO graph-scatter trace ratios on full spatial features and fixed-cardinality iterative selection. BN feature locations, residual-group summation, deterministic initialization and measured-latency allocation are disclosed adaptations. Neither is presented as a bit-identical full original-paper reproduction.

[Taylor primary paper](https://arxiv.org/pdf/1906.10771) · [CATRO primary paper](https://arxiv.org/html/2110.10921v2)

## Limits

- Development-selected; final test untouched
- Only two seeds and thirteen validation filename groups
- Eight-candidate/two-iteration bounded search, one recovered shortlist member; no optimality claim
- Short-stage infeasible candidates are not given full recovery; infeasibility does not prove irrecoverable predictive harm
- CPU/CUDA profiles are separate resident forward measurements, not end-to-end throughput or repeated-session uncertainty
- Taylor and CATRO criteria are explicitly adapted: residual dependencies and latency allocation differ from original algorithms
- CATRO uses full spatial BN-feature trace ratios, exact fixed-cardinality iteration; replaces published FLOPs architecture allocation
- M2 inherited/scratch controls are contextual; not every selected M4 topology is retrained from initialization
- M3 did not establish persistent patient-specific vulnerability; no novelty or clinical claim follows automatically

[Exact configuration](../../../experiment/m4-comparison-20261206/config.json) · [All metrics and comparisons](../../../experiment/m4-comparison-20261206/review.json) · [M5 handoff](../../../experiment/m4-comparison-20261206/m5_handoff.json)

## Interpretation addendum and figures

Dense group sensitivity and specificity are at 100% for all four parents: **True**.

With nine malignant groups and four benign groups, one error changes group sensitivity by 11.11 percentage points or specificity by 25 points. The frozen 1/2-point margins therefore permit no group errors. Feasible constrained models cannot improve those already-perfect group rates on this fold; the relevant development distinctions are whether a method reaches a latency target while preserving quality, image metrics/loss, and achieved latency.

A no-feasible-candidate result means the bounded short-stage search failed its criteria. Rejected candidates were not fully recovered; this does not demonstrate irrecoverable harm or that a larger/different search would fail. A fixed-versus-recomputed-ranking ablation is uninformative in cells that stop before a second iteration. No held-out-test superiority, statistical significance or established novelty is claimed.

Encoded model filenames use `pNNNNbp` for the removed fraction of dependency-group channel widths in basis points, not parameter sparsity. Actual topology, parameter count and selected epoch are saved separately. Rows retaining the dense reference after an infeasible search are not trained/pruned-method performance.

Short/full recovery changes and descriptive selected-variant ranking stability are saved in [recovery_analysis.json](../../../experiment/m4-comparison-20261206/recovery_analysis.json). These comparisons concern the recovered shortlist, not the untrained rejected candidates.


![Accuracy and latency](../../../experiment/m4-comparison-20261206/figures/accuracy_latency.png)

![Recovery curves](../../../experiment/m4-comparison-20261206/figures/recovery_curves.png)
