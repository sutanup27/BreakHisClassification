# M5 — final BreaKHis validation and research conclusions

Frozen final matrix: **22 model/configuration records**, **1229 test images**, **11 filename/duplicate groups**. Three randomized-order CPU/GPU timing sessions per model. Final predictions were generated after the evaluation list and analysis code were locked.

This is a single grouped BreaKHis holdout, not multi-fold out-of-fold evaluation or external-dataset replication. Results describe this university pilot.

## Final results

| Experiment | Test accuracy | Group sensitivity | Group specificity | Group FN / FP | CPU median | GPU median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| resnet18-s102-dense | 83.32% | 100.00% | 66.67% | 0 / 1 | 66.55 ms | 1.60 ms |
| resnet18-s103-dense | 84.13% | 100.00% | 66.67% | 0 / 1 | 66.85 ms | 1.51 ms |
| vgg-s102-dense | 84.38% | 100.00% | 66.67% | 0 / 1 | 240.27 ms | 2.08 ms |
| vgg-s103-dense | 84.46% | 100.00% | 100.00% | 0 / 0 | 240.27 ms | 2.01 ms |
| mobilenet_v3_small-s102-dense | 82.91% | 87.50% | 66.67% | 1 / 1 | 4.08 ms | 3.03 ms |
| mobilenet_v3_small-s103-dense | 85.60% | 100.00% | 66.67% | 0 / 1 | 4.05 ms | 3.01 ms |
| resnet18-s102-A | 85.03% | 100.00% | 66.67% | 0 / 1 | 20.07 ms | 3.25 ms |
| resnet18-s103-A | 85.11% | 100.00% | 66.67% | 0 / 1 | 19.26 ms | 3.19 ms |
| resnet18-s103-B | 85.11% | 100.00% | 66.67% | 0 / 1 | 19.97 ms | 1.59 ms |
| resnet18-s103-D | 85.11% | 100.00% | 66.67% | 0 / 1 | 19.92 ms | 1.55 ms |
| resnet18-s103-D_mean | 85.11% | 100.00% | 66.67% | 0 / 1 | 20.06 ms | 3.15 ms |
| resnet18-s103-D_image | 85.11% | 100.00% | 66.67% | 0 / 1 | 20.36 ms | 1.62 ms |
| resnet18-s103-D_fixed | 85.11% | 100.00% | 66.67% | 0 / 1 | 19.95 ms | 1.58 ms |
| vgg-s102-A | 84.54% | 100.00% | 66.67% | 0 / 1 | 223.55 ms | 1.97 ms |
| vgg-s102-F | 83.32% | 100.00% | 66.67% | 0 / 1 | 214.83 ms | 1.94 ms |
| vgg-s103-A | 83.40% | 100.00% | 66.67% | 0 / 1 | 223.86 ms | 1.99 ms |
| resnet18-s102-m2-l1_channel | 79.74% | 100.00% | 66.67% | 0 / 1 | 8.21 ms | 1.53 ms |
| resnet18-s102-m2-narrow_scratch | 76.57% | 87.50% | 66.67% | 1 / 1 | 8.12 ms | 1.51 ms |
| resnet18-s102-m2-dense_continue | 86.25% | 100.00% | 66.67% | 0 / 1 | 66.88 ms | 1.63 ms |
| vgg-s102-m2-l1_channel | 84.54% | 100.00% | 66.67% | 0 / 1 | 66.71 ms | 1.21 ms |
| vgg-s102-m2-narrow_scratch | 81.94% | 100.00% | 100.00% | 0 / 0 | 67.87 ms | 1.18 ms |
| vgg-s102-m2-dense_continue | 85.03% | 100.00% | 66.67% | 0 / 1 | 235.73 ms | 2.08 ms |

CPU/GPU values are medians of three session medians, batch one, resident float32 forward only. Raw samples, per-session p95, session ranges, memory measurements and separately measured end-to-end subset timings are saved in timing records. “M2” controls have their original M2 topology/training budgets; they are contextual controls, not scratch retraining of each M4 topology.

## O1 — vulnerability evidence

M3 found no clear persistent malignant-group vulnerability after its short recovery intervention. The final evaluation does not retroactively establish that mechanism.

## O2 — proposed-method evidence

The proposed D model was available for only ResNet18 seed 103; the other three backbone/seed searches were infeasible under the frozen bounded M4 rule. Its paired comparison with B is therefore one available setting, not replicated superiority.

| D minus B, ResNet18 seed 103 | Difference | Paired 95% CI |
| --- | ---: | --- |
| group_sensitivity | 0.00 pp | [0.00, 0.00] pp |
| group_specificity | 0.00 pp | [0.00, 0.00] pp |
| group_balanced_accuracy | 0.00 pp | [0.00, 0.00] pp |
| image_accuracy | 0.00 pp | [0.00, 0.00] pp |

The declared sensitivity-improvement rule is met: **False**. No repeatable proposed-method advantage or established novelty is demonstrated. A zero paired difference can reflect identical predictions; it does not validate a distinct useful mechanism.

## O3 — practical value and robustness

| Frozen comparison | CPU reduction across sessions | 5% reduction in every session | Group preservation supported by paired CI |
| --- | --- | --- | --- |
| resnet18-s103-D versus resnet18-s103-B | -1.1% to 2.8% | False | True |
| resnet18-s102-A versus resnet18-s102-dense | 69.8% to 71.6% | True | True |
| resnet18-s103-A versus resnet18-s103-dense | 69.6% to 71.2% | True | True |
| resnet18-s103-B versus resnet18-s103-dense | 69.6% to 70.1% | True | True |
| resnet18-s103-D versus resnet18-s103-dense | 69.5% to 71.0% | True | True |
| resnet18-s103-D_mean versus resnet18-s103-dense | 69.6% to 70.2% | True | True |
| resnet18-s103-D_image versus resnet18-s103-dense | 68.7% to 69.8% | True | True |
| resnet18-s103-D_fixed versus resnet18-s103-dense | 69.5% to 71.6% | True | True |
| vgg-s102-A versus vgg-s102-dense | 5.1% to 7.0% | True | True |
| vgg-s102-F versus vgg-s102-dense | 9.7% to 10.6% | True | True |
| vgg-s103-A versus vgg-s103-dense | 6.0% to 6.8% | True | False |
| resnet18-s102-m2-l1_channel versus resnet18-s102-dense | 87.2% to 87.7% | True | True |
| resnet18-s102-m2-narrow_scratch versus resnet18-s102-dense | 87.7% to 88.3% | True | False |
| resnet18-s102-m2-dense_continue versus resnet18-s102-dense | -0.5% to 2.3% | False | True |
| vgg-s102-m2-l1_channel versus vgg-s102-dense | 70.6% to 73.6% | True | True |
| vgg-s102-m2-narrow_scratch versus vgg-s102-dense | 71.8% to 72.3% | True | True |
| vgg-s102-m2-dense_continue versus vgg-s102-dense | -0.2% to 3.1% | False | True |

These checks separate measured speed from quality preservation. Passing one does not imply passing the other. Bootstrap intervals are conditional on fitted models; no pooled-seed independent-patient claim or multiplicity-adjusted confirmatory superiority claim is made.

### Existing seed repeats

| Model / method | Seed 102 accuracy | Seed 103 accuracy | Difference |
| --- | ---: | ---: | ---: |
| mobilenet_v3_small / dense | 82.91% | 85.60% | 2.69 pp |
| resnet18 / A | 85.03% | 85.11% | 0.08 pp |
| resnet18 / dense | 83.32% | 84.13% | 0.81 pp |
| vgg / A | 84.54% | 83.40% | 1.14 pp |
| vgg / dense | 84.38% | 84.46% | 0.08 pp |

Per-magnification and subtype metrics, class confusion matrices and support are in `robustness.json`. These are exploratory subgroup descriptions, not independent tests.

## Limits and conclusion

- One filename/duplicate-group-separated holdout; group identifiers are dataset surrogates, not independently verified clinical patient identifiers.
- Only 11 test groups. Class-stratified bootstrap intervals can be degenerate at perfect observed rates; this cannot establish population-perfect sensitivity or specificity.
- Existing two-seed repeats are available for dense models and magnitude A, but D has only one feasible recovered setting. No extra folds, new training seeds or external dataset were run.
- Published Taylor/CATRO comparators were adapted, as disclosed in M4; they are not full original-paper reproductions.
- Separate-process timing sessions share one host and power environment. CPU RSS is a snapshot, not peak inference memory. GPU allocator peaks exclude other processes. End-to-end timing uses a fixed four-image cached-filesystem-sensitive workload.
- No exported-runtime, energy, clinical safety or cross-dataset generalization claim.
- No training, threshold adjustment, compression selection or configuration replacement was performed using these test results. All frozen results are retained, including unfavorable ones.

**Conclusion:** physical pruning has measurable deployment tradeoffs, but the proposed group-aware method has not shown a repeatable incremental advantage. The defensible research outcome is an empirical evaluation with a negative mechanism finding; further method development would require new development experiments and a new untouched evaluation design.

## Reproduction and artifacts

Run `python -B tools/run_m5.py --verify-only` to audit all six completed steps. The frozen source/configuration/checkpoint hashes are in `plan.json`; predictions and inference-only model files are under `results/<experiment>/`. Do not use test results to replace the frozen configurations.

[Frozen plan](../../../experiment/m5-final-20261207/plan.json) · [All metrics/configuration/model paths (CSV)](../../../experiment/m5-final-20261207/results.csv) · [Paired uncertainty](../../../experiment/m5-final-20261207/uncertainty.json) · [Repeated timing](../../../experiment/m5-final-20261207/timing.json) · [Robustness](../../../experiment/m5-final-20261207/robustness.json)

![Test accuracy and CPU latency](../../../experiment/m5-final-20261207/figures/test_accuracy_latency_readable.png)

![Proposed-method paired differences](../../../experiment/m5-final-20261207/figures/proposed_paired_uncertainty.png)
