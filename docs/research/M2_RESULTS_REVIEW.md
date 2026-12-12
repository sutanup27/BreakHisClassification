# M2 baseline quality and frontier review

Real validation-only review. All 36 required controls verified. This completes the bounded CPU-primary M2 study; final test, vulnerability findings, proposed-method claims and repeated timing uncertainty belong to later milestones.

## Selected baselines

| Model | Accuracy | Balanced | Sensitivity | Specificity | CPU ms | Selected / executed epoch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| resnet18 | 93.65% | 91.98% | 98.78% | 85.17% | 64.41 | 9 / 60 |
| vgg | 92.06% | 89.64% | 99.51% | 79.76% | 238.84 | 24 / 40 |
| mobilenet_v3_small | 91.53% | 89.72% | 97.08% | 82.36% | 3.88 | 11 / 60 |

## Repeat parents

| Model | Seed | Accuracy | Balanced | Change from primary accuracy |
| --- | ---: | ---: | ---: | ---: |
| resnet18 | 103 | 92.59% | 90.97% | -1.06 percentage points |
| vgg | 103 | 93.57% | 92.07% | +1.51 percentage points |
| mobilenet_v3_small | 103 | 90.17% | 87.33% | -1.36 percentage points |

Selected primary parents meet the registered baseline acceptance policy. Their complete recipes and class rates are retained in baselines.json. Pruned models are evaluated against their own frozen parent.

## Curves and stability

Early selected checkpoints and later validation-loss increases indicate overfitting/selection sensitivity. Executing the full allowance is not evidence of convergence. The complete selected/last losses and per-epoch curves are in m3_handoff.json.

| Model | Selected train / validation loss | Last train / validation loss |
| --- | ---: | ---: |
| resnet18 seed 102 | 0.0254 / 0.2345 | 0.0008 / 0.4364 |
| vgg seed 102 | 0.0584 / 0.2142 | 0.0510 / 0.2197 |
| mobilenet_v3_small seed 102 | 0.0328 / 0.3084 | 0.0016 / 1.0368 |
| resnet18 seed 103 | 0.0066 / 0.2836 | 0.0009 / 0.4111 |
| vgg seed 103 | 0.1153 / 0.1531 | 0.0749 / 0.3570 |
| mobilenet_v3_small seed 103 | 0.0266 / 0.7804 | 0.0005 / 0.9589 |

## Complete control results

| Model | Seed | Method | Ratio | Stage | Accuracy | Balanced | Sensitivity | Specificity | CPU ms | Speedup |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| resnet18 | 102 | l1_channel | 0.25 | finetuned | 89.49% | 87.14% | 96.72% | 77.56% | 13.94 | 4.62x |
| resnet18 | 102 | l1_channel | 0.25 | pruned | 62.25% | 50.00% | 100.00% | 0.00% | 13.98 | 4.61x |
| resnet18 | 102 | random_channel | 0.25 | finetuned | 91.91% | 91.13% | 94.29% | 87.98% | 15.89 | 4.05x |
| resnet18 | 102 | random_channel | 0.25 | pruned | 62.25% | 50.00% | 100.00% | 0.00% | 60.27 | 1.07x |
| resnet18 | 102 | l1_mask | 0.25 | finetuned | 91.53% | 89.49% | 97.81% | 81.16% | 24.74 | 2.60x |
| resnet18 | 102 | l1_mask | 0.25 | pruned | 93.19% | 91.65% | 97.93% | 85.37% | 24.73 | 2.60x |
| resnet18 | 102 | narrow_scratch | 0.25 | dense | 87.14% | 84.27% | 95.99% | 72.55% | 13.97 | 4.61x |
| resnet18 | 102 | l1_channel | 0.5 | finetuned | 89.41% | 87.23% | 96.11% | 78.36% | 8.09 | 7.96x |
| resnet18 | 102 | l1_channel | 0.5 | pruned | 62.86% | 50.80% | 100.00% | 1.60% | 8.06 | 7.99x |
| resnet18 | 102 | random_channel | 0.5 | finetuned | 87.67% | 84.89% | 96.23% | 73.55% | 31.01 | 2.08x |
| resnet18 | 102 | random_channel | 0.5 | pruned | 62.25% | 50.00% | 100.00% | 0.00% | 53.89 | 1.20x |
| resnet18 | 102 | l1_mask | 0.5 | finetuned | 91.38% | 89.21% | 98.06% | 80.36% | 24.79 | 2.60x |
| resnet18 | 102 | l1_mask | 0.5 | pruned | 87.44% | 83.49% | 99.64% | 67.33% | 24.79 | 2.60x |
| resnet18 | 102 | narrow_scratch | 0.5 | dense | 87.44% | 84.67% | 95.99% | 73.35% | 7.85 | 8.21x |
| resnet18 | 102 | l1_channel | 0.75 | finetuned | 86.01% | 82.65% | 96.35% | 68.94% | 4.17 | 15.46x |
| resnet18 | 102 | l1_channel | 0.75 | pruned | 62.25% | 50.00% | 100.00% | 0.00% | 4.17 | 15.45x |
| resnet18 | 102 | random_channel | 0.75 | finetuned | 85.33% | 81.35% | 97.57% | 65.13% | 3.99 | 16.15x |
| resnet18 | 102 | random_channel | 0.75 | pruned | 62.25% | 50.00% | 100.00% | 0.00% | 26.85 | 2.40x |
| resnet18 | 102 | l1_mask | 0.75 | finetuned | 90.77% | 88.33% | 98.30% | 78.36% | 24.67 | 2.61x |
| resnet18 | 102 | l1_mask | 0.75 | pruned | 62.25% | 50.00% | 100.00% | 0.00% | 24.66 | 2.61x |
| resnet18 | 102 | narrow_scratch | 0.75 | dense | 87.90% | 85.27% | 95.99% | 74.55% | 3.90 | 16.54x |
| resnet18 | 102 | dense_continue | None | finetuned | 91.83% | 90.01% | 97.45% | 82.57% | 65.66 | 0.98x |
| resnet18 | 103 | l1_channel | 0.5 | finetuned | 88.73% | 86.17% | 96.60% | 75.75% | 8.08 | 8.11x |
| resnet18 | 103 | l1_channel | 0.5 | pruned | 62.25% | 50.00% | 100.00% | 0.00% | 8.04 | 8.15x |
| resnet18 | 103 | random_channel | 0.5 | finetuned | 87.82% | 84.74% | 97.33% | 72.14% | 52.66 | 1.25x |
| resnet18 | 103 | random_channel | 0.5 | pruned | 62.25% | 50.00% | 100.00% | 0.00% | 53.88 | 1.22x |
| resnet18 | 103 | l1_mask | 0.5 | finetuned | 91.23% | 89.32% | 97.08% | 81.56% | 24.17 | 2.71x |
| resnet18 | 103 | l1_mask | 0.5 | pruned | 86.01% | 81.86% | 98.78% | 64.93% | 24.07 | 2.73x |
| resnet18 | 103 | narrow_scratch | 0.5 | dense | 86.84% | 84.18% | 95.02% | 73.35% | 7.49 | 8.76x |
| resnet18 | 103 | dense_continue | None | finetuned | 92.36% | 90.79% | 97.21% | 84.37% | 63.21 | 1.04x |
| vgg | 102 | l1_channel | 0.25 | finetuned | 91.75% | 89.51% | 98.66% | 80.36% | 130.75 | 1.83x |
| vgg | 102 | l1_channel | 0.25 | pruned | 37.75% | 50.00% | 0.00% | 100.00% | 130.94 | 1.82x |
| vgg | 102 | random_channel | 0.25 | finetuned | 91.38% | 88.93% | 98.91% | 78.96% | 131.15 | 1.82x |
| vgg | 102 | random_channel | 0.25 | pruned | 61.88% | 49.70% | 99.39% | 0.00% | 132.29 | 1.81x |
| vgg | 102 | l1_mask | 0.25 | finetuned | 93.49% | 91.74% | 98.91% | 84.57% | 236.67 | 1.01x |
| vgg | 102 | l1_mask | 0.25 | pruned | 87.44% | 83.41% | 99.88% | 66.93% | 237.39 | 1.01x |
| vgg | 102 | narrow_scratch | 0.25 | dense | 87.67% | 85.09% | 95.63% | 74.55% | 135.11 | 1.77x |
| vgg | 102 | l1_channel | 0.5 | finetuned | 90.02% | 88.00% | 96.23% | 79.76% | 63.76 | 3.75x |
| vgg | 102 | l1_channel | 0.5 | pruned | 64.30% | 59.45% | 79.22% | 39.68% | 64.15 | 3.72x |
| vgg | 102 | random_channel | 0.5 | finetuned | 88.50% | 85.32% | 98.30% | 72.34% | 63.92 | 3.74x |
| vgg | 102 | random_channel | 0.5 | pruned | 62.25% | 50.00% | 100.00% | 0.00% | 65.51 | 3.65x |
| vgg | 102 | l1_mask | 0.5 | finetuned | 92.51% | 90.47% | 98.78% | 82.16% | 237.21 | 1.01x |
| vgg | 102 | l1_mask | 0.5 | pruned | 62.93% | 50.90% | 100.00% | 1.80% | 237.71 | 1.00x |
| vgg | 102 | narrow_scratch | 0.5 | dense | 87.07% | 83.81% | 97.08% | 70.54% | 65.73 | 3.63x |
| vgg | 102 | l1_channel | 0.75 | finetuned | 91.23% | 89.32% | 97.08% | 81.56% | 18.89 | 12.65x |
| vgg | 102 | l1_channel | 0.75 | pruned | 38.12% | 47.70% | 8.63% | 86.77% | 19.48 | 12.26x |
| vgg | 102 | random_channel | 0.75 | finetuned | 88.88% | 86.14% | 97.33% | 74.95% | 18.70 | 12.77x |
| vgg | 102 | random_channel | 0.75 | pruned | 62.25% | 50.00% | 100.00% | 0.00% | 19.47 | 12.27x |
| vgg | 102 | l1_mask | 0.75 | finetuned | 91.83% | 89.65% | 98.54% | 80.76% | 238.64 | 1.00x |
| vgg | 102 | l1_mask | 0.75 | pruned | 37.75% | 50.00% | 0.00% | 100.00% | 239.16 | 1.00x |
| vgg | 102 | narrow_scratch | 0.75 | dense | 87.97% | 84.42% | 98.91% | 69.94% | 19.82 | 12.05x |
| vgg | 102 | dense_continue | None | finetuned | 93.19% | 91.46% | 98.54% | 84.37% | 230.26 | 1.04x |
| vgg | 103 | l1_channel | 0.5 | finetuned | 90.77% | 89.20% | 95.63% | 82.77% | 63.47 | 3.76x |
| vgg | 103 | l1_channel | 0.5 | pruned | 62.25% | 50.00% | 100.00% | 0.00% | 63.75 | 3.74x |
| vgg | 103 | random_channel | 0.5 | finetuned | 90.47% | 87.73% | 98.91% | 76.55% | 63.98 | 3.73x |
| vgg | 103 | random_channel | 0.5 | pruned | 62.25% | 50.00% | 100.00% | 0.00% | 65.64 | 3.63x |
| vgg | 103 | l1_mask | 0.5 | finetuned | 92.21% | 89.99% | 99.03% | 80.96% | 236.22 | 1.01x |
| vgg | 103 | l1_mask | 0.5 | pruned | 89.33% | 85.91% | 99.88% | 71.94% | 236.90 | 1.01x |
| vgg | 103 | narrow_scratch | 0.5 | dense | 87.52% | 84.06% | 98.18% | 69.94% | 66.40 | 3.59x |
| vgg | 103 | dense_continue | None | finetuned | 92.06% | 89.91% | 98.66% | 81.16% | 229.14 | 1.04x |

## Observed primary-seed comparisons

- resnet18 seed 102: random channel selection exceeded L1 image accuracy at 1/3 ratios and tied at 0/3. The fastest recovered channel candidate used random_channel at 75%, with 85.33% accuracy, 65.13% specificity and 16.15x observed CPU speedup.
- vgg seed 102: random channel selection exceeded L1 image accuracy at 0/3 ratios and tied at 0/3. The fastest recovered channel candidate used random_channel at 75%, with 88.88% accuracy, 74.95% specificity and 12.77x observed CPU speedup.

Compare every method and ratio using the table above. Image accuracy, sensitivity and specificity can move in different directions. Fifty-percent repeats quantify seed variation on the same validation groups.

## Fairness, cost and frontier

Within-family/seed/recipe strata preserve shared parents, preprocessing, evaluation runtime and timing policy. Pruning and continuation receive F=10; scratch receives B+F. Scratch topology-discovery dependencies are included explicitly in lifecycle costs. Cross-family results have differing optimizers, budgets and capacities and are contextual only. Parent work is shared, not multiplied into study totals; repeated role rows do not add fits. Cost scope includes reused references once; original pilots and earlier paused controls remain separate sunk work.

Dominance maximizes malignant sensitivity and benign specificity while minimizing CPU median latency. Ties retain both identities. frontier.json retains all candidates, invalid diagnostics, matched fronts and contextual fronts; frontier.svg visualizes both seeds. Negative/zero gains are retained. Physical channel pruning reduces CPU latency; masks retain dense dimensions and can be slower. Measurements are resident synthetic batch-one forwards, excluding loading/preprocessing.

## Limitations and M3 handoff

- Validation-selected, not held-out test performance
- Only 13 validation filename groups
- Repeat seed at 50% only; no significance claim
- Single CPU timing profile per candidate; no repeated-session uncertainty
- Finite recipe search; early selected checkpoints do not prove convergence
- Scratch controls share the family recipe without independent hyperparameter tuning
- Costs cover local experiments; source ImageNet pretraining is external
- GPU measurement coverage: Complete separate CUDA profiles. CPU remains the primary deployment measurement.

m3_handoff.json binds immutable selected parent checkpoints, selected epochs, seeds, prediction envelopes, filename groups/subtypes/components, manifest, initialization/topology references, pruning metadata and per-run/lifecycle costs. File hashes allow M3 to verify inputs before use. No copied weights or image data are created. M3 must compute new perturbation damage and stability; this review does not establish that hypothesis.

Machine-readable tables: baselines.json / baselines.csv. Completed/failed/unneeded recipe opportunities are all retained. The older F=5 cohort is not mixed into this F=10 comparison.