# Baseline improvement — 10 November 2026

Active study: `m2-baseline-improvement-20261110`.

The retained pretrained parents now support a completed M2 control study. All 36
matched controls, two repeat parents and 65 CPU/CUDA evaluation points are verified.
See [the M2 results review](M2_RESULTS_REVIEW.md).

## Retained baselines

The campaign is closed. Each model retains its highest validation image accuracy
run, with balanced accuracy and specificity as tie breakers.

| Model | Retained run | Accuracy | Specificity | Selected epoch |
| --- | --- | ---: | ---: | ---: |
| ResNet18 | m2b90-resnet18-r1-s103 | 92.36% | 84.97% | 3 |
| Custom VGG | m2b90-vgg-r4-s102 | 91.15% | 78.56% | 6 |
| MobileNetV3 Small | m2b90-mobilenet-r4-s102 | 90.32% | 77.15% | 3 |

ResNet18 passed the campaign screen on both seeds. VGG and MobileNet each fell
short of the 80% specificity screen and remain candidates for further evaluation.
The retained run folders, checkpoints, exact configs, split manifest and
pretrained weight provenance support reproduction and future evaluation.

## Initialization and registered recipes

ResNet18 and MobileNetV3 Small use official torchvision ImageNet1K V1 weights and
new binary heads. Custom VGG transfers eight Conv/BN blocks from VGG11-BN, retaining
its custom pooling layout and fresh head. Source convolution biases are folded
into BN running means because custom convolutions have no biases. This is adapted
feature initialization, not stock torchvision VGG11-BN. Weight URLs and SHA256
hashes are frozen in the study's `pretrained_sources.json`.

| Model | First recipe | Further candidates if needed |
| --- | --- | --- |
| ResNet18 | Adam, LR 0.0001, decay 0.0001, 20 epochs | Adam 0.00003/30 epochs; SGD 0.001/35; Adam 0.0003/25 |
| MobileNetV3 Small | Adam, LR 0.0001, decay 0.0001, 25 epochs | Adam 0.00003/35; SGD 0.001/40; Adam 0.0003/30 |
| Custom VGG | Adam, LR 0.00003, decay 0.0001, 20 epochs | Adam 0.0001/25; SGD 0.001/30; Adam 0.00001/35 |

All use cosine schedules, batch 32, full-model fine-tuning and the existing
transforms. The policy records complete alternative decay values. No hidden
backbone-freezing phase, class weighting or resplitting is introduced.

Official sources: [VGG](https://github.com/pytorch/vision/blob/main/torchvision/models/vgg.py),
[ResNet](https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py),
[MobileNetV3](https://github.com/pytorch/vision/blob/main/torchvision/models/mobilenetv3.py).
Numeric fine-tuning candidates are project choices, not published BreaKHis recipes.

## Iteration and acceptance

Keep the existing pooled binary split, accepted source and preprocessing. New
checkpoint selection uses validation image accuracy; earlier group-balanced
selection belongs to the archived cohort. No held-out test feedback is used.

A passing run must exceed 90% image accuracy, reach at least 85% image balanced
accuracy and at least 80% sensitivity and specificity. These are project thresholds.

For each model, try seed 102. If it passes, repeat the identical recipe with seed
103. Accept only if both pass; otherwise advance to the next registered recipe.
Maximum four recipes per model; all failures and unfavorable results are retained.
Stop with a needs-review status if search or compute allocation is exhausted.
Success is not presumed, and seeds are not independent patient samples.

Run one GPU fit at a time, up to eight continuous hours with one-hour rests and a
48-compute-hour ceiling. `execution/PAUSE` requests a stop before the next fit.
Committed-epoch resume restores optimizer/scheduler/RNG and never reapplies
pretrained weights. Source, controller, policy, split and weight hashes are frozen.

## Reproduce a retained run

Use the retained JSON configuration with a fresh run ID. This example uses VGG.

```powershell
.\.venv313\Scripts\python.exe run_experiment.py --config artifacts/baselines/m2-baseline-improvement-20261110/configs/m2b90-vgg-r4-s102.json --run-id reproduce-vgg-r4-s102
```

The study's development/retained_baselines.json records the exact configs,
selected checkpoint hashes, split hash, weight provenance and runtime identity.
Use the same environment and device for numerical reproduction.

The [training configurations](../training_configurations.html) page and CSV
list the retained training settings. The [results report](../results.html)
contains the three retained validation reports.
