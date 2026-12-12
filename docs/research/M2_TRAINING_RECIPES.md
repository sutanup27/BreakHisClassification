# M2.4 model-specific recipes and configuration tracking

Updated: 9 November 2026. Active revision:
`configs/baselines/m2_model_tuning.json` / `m2-model-tuning-20261109`.
This is real BreaKHis training on the accepted binary v1 source, pooled
magnifications, with the existing filename-group split. No test feedback is used.

## Why revise the training recipes?

The first study tested Adam at LR 0.0001, with constant/cosine schedules and mostly
20 epochs. Its selected pooled primary-seed validation results were VGG 88.43%,
ResNet18 85.33% and MobileNetV3-Small 84.04% image accuracy. Those results and all
failed/unfavorable settings stay available as the earlier fixed-recipe cohort.
The user requested broader model-specific LR/optimizer/epoch exploration.

## Internet sources and how they inform these candidates

- [Torchvision classification training references](https://github.com/pytorch/vision/blob/main/references/classification/README.md): the reference recipes differ by architecture. ResNet uses momentum SGD; MobileNetV3 has a substantially longer RMSprop-based ImageNet recipe. Their multi-GPU batch sizes, schedules and learning rates are starting-point context, not directly transferable settings for this small single-GPU study. Our custom VGG includes BN and is not a stock non-BN VGG.
- [PyTorch transfer-learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html): pretrained initialization and frozen-feature training are distinct approaches. The current primary experiment retains random initialization; pretrained comparisons would need a separate recorded cohort. No weights are downloaded by this search.
- [Original BreaKHis dataset paper](https://www.inf.ufpr.br/lesoliveira/download/TBME-00608-2015-R2-preprint.pdf): dataset/protocol and evaluation definitions matter when comparing recognition rates. A percentage reported with another split/task/aggregation is not an automatic target for our validation set.

These sources motivate trying different optimization regimes. The numeric
candidates below are project adaptations, not recipes claimed by those sources
for this exact dataset. The current CLI supports Adam and momentum-SGD; the
ImageNet RMSprop recipe is not silently substituted into the code.

## Registered bounded candidates

| Model | First new recipe | Conditional second recipe |
| --- | --- | --- |
| VGG | Adam, LR 0.0003, decay 0.0005, cosine, 30 epochs | SGD, LR 0.01, decay 0.0005, cosine, 40 epochs |
| ResNet18 | SGD, LR 0.01, decay 0.0001, cosine, 40 epochs | Adam, LR 0.0003, decay 0.0005, cosine, 35 epochs |
| MobileNetV3-Small | Adam, LR 0.001, decay 0.0001, cosine, 40 epochs | SGD, LR 0.01, decay 0.0001, cosine, 50 epochs |

Batch size 32, workers zero, deterministic fitting and preprocessing stay recorded
in every config. SGD uses the existing momentum 0.9 implementation. A changed
recipe/epoch allowance starts a new experiment ID; it never changes an old exact
resume schedule. Earlier baseline trials are reused as reference observations,
not counted as new independent fits.

At most two new trials are permitted per model. A second is tried if the first
fails or the best completed baseline misses the quality screen or is still
improving near its budget end. The latter check requires a late best epoch and
improvement over the preceding three-epoch validation window. All failed/skipped
opportunities are retained in the registry. No repeated search on held-out test.

## Quality and selection policy

No university accuracy minimum was supplied when this policy was registered.
Project triage thresholds are image balanced accuracy >=80%, malignant sensitivity
>=85%, benign specificity >=75%, and group balanced accuracy >=90%. These are
screening choices, not clinical acceptance criteria or promises of generalization.
The raw image-accuracy target is unset. With only 13 validation filename groups,
perfect group accuracy alone does not settle model quality.

Trial checkpoint selection remains the existing validation group-balanced rule
with lower-loss tie breaking. Across completed recipe trials, the recorded policy
is: screening eligibility, group balanced accuracy, image balanced accuracy,
lower validation cross-entropy, earlier registered trial. Learning curves and
all class rates are retained. Exhausting the bounded search leaves a visible
needs-review flag if the best model still misses the screen; no score is invented.
This is baseline adequacy review, not the proposed class-aware pruning method.

## Revised matched control cohort

After primary-seed recipe selection, freeze each model's parent and settings.
Use that same recipe for repeat seed 103, without separately tuning on the repeat.
VGG and ResNet18 each retain the full ratios 0.25/0.50/0.75 and repeat ratio 0.50,
with L1 channels, seeded-random channels, L1 masks, narrow scratch and dense
continuation. Ranking seed is 202. Each selected primary compact/dense reference
and both repeat families remain represented.

Every pruning and continuation control receives **F=10** fresh recovery epochs;
scratch receives **selected family B + 10** epochs from fresh numerical state.
All controls within a family share optimizer/LR/schedule/batch and parent binding.
Old F=5 results are a separate context; no cherry-picked per-ratio recovery budget
is mixed into the new comparison. Compact models use their own declared total
training budget and are contextual cross-family comparisons, not equal-compute
claims. Parent selected epoch and executed B remain separate.

The original study was paused cleanly after its current job. Its plan/results
remain intact and explicitly incomplete as the earlier cohort. The new controller
preserves all required model/ratio/seed/control cases; software execution and
scientific quality completeness remain distinct.

## Outputs, rest and completion

- [Readable configuration/outcome page](../training_configurations.html): model,
  situation, optimizer, LR, decay, epoch budget/selection, batch, metrics, failures.
- [Full experiment metrics](../results.html): per-role reports and all saved fields.
- `docs/training_configurations.csv`: combined ledger including complete config,
  effective fitting settings and epoch history JSON columns.
- `artifacts/baselines/m2-model-tuning-20261109/development/configuration_tracker.json`
  and `.csv`: search/revised-cohort records, choices and why a configuration passed
  or failed its screen.
- Its `execution/live_status.json`, `execution/ledger.json`, `inputs.json` and
  `capacity.json`: live jobs, exact attempts, frozen policy/core/controller/data
  hashes and budget estimate.

The measured conservative maximum estimate is about 29.2 hours including previous
work, up to six new trials, the full revised cohort and coordination overhead.
The allocation ceiling is 48h across up to six eight-hour sessions, within the
agreed 7-9-day research window; it is not a runtime guarantee. The first revised
session shares the original continuous-use clock, ending by job-boundary headroom
before approximately 05:42 IST on 9 November. No parallel GPU fitting is launched.
A supervisor now automatically schedules one hour of rest between sessions,
up to the six-session/48h allocation. It stops for failures, a pause request or
allocation exhaustion; it launches no parallel fitting. After all runs, an
independent audit verifies 36 matched control cases, primary references and repeat
parent bindings before updating the tracker. To manually resume after stopping
the supervisor, use:

```powershell
.\.venv313\Scripts\python.exe tools/model_recipe_study.py --policy configs/baselines/m2_model_tuning.json
```

An empty `execution/PAUSE` file in the new study requests a stop before another
fit starts. Remove that request manually after resting. Do not launch a second
worker; the study lease prevents duplicate execution. Current logs are
`artifacts/m2-model-tuning-20261109.log` and `...-error.log`.

M2.4 stays **in progress** until the revised required cohort actually completes.
M2.5 then reviews baseline strength, budget fairness, stability and the frontier.
Final test inference remains separate; no accuracy improvement is guaranteed.


Automatic campaign status is `execution/campaign_status.json`; logs are
`artifacts/m2-model-tuning-campaign.log` and `...-error.log`. Its completion audit
writes `development/completion.json` and an evidence block in the milestone tracker.
That execution check does not certify clinical performance, final-test accuracy or
research novelty. M2.5 quality/frontier interpretation is still separate.
