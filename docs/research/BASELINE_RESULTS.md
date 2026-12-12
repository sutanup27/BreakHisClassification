# Confirmed baseline recipes

Validation results; selected seed 102 and a fixed seed-103 repeat. Final test remains untouched.

| Model | Seed 102 accuracy | Seed 103 accuracy | LR | Optimizer | Batch | Epochs | Config | Model |
| --- | ---: | ---: | ---: | --- | ---: | ---: | --- | --- |
| resnet18 | 93.65% | 92.59% | 3e-05 | adam | 32 | 60 | D:\Sutanu_WorkSpace\BreakHis\BreakHisClassification\artifacts\experiments\b96-resnet18-r1-s102\config.json | D:\Sutanu_WorkSpace\BreakHis\checkpoint\binary\all\resnet18\b96-resnet18-r1-s102\train.pth |
| vgg | 92.06% | 93.57% | 0.0003 | sgd | 16 | 40 | D:\Sutanu_WorkSpace\BreakHis\BreakHisClassification\artifacts\experiments\b96hp-vgg-r6-s102\config.json | D:\Sutanu_WorkSpace\BreakHis\checkpoint\binary\all\vgg\b96hp-vgg-r6-s102\train.pth |
| mobilenet_v3_small | 91.53% | 90.17% | 0.01 | sgd | 32 | 60 | D:\Sutanu_WorkSpace\BreakHis\BreakHisClassification\artifacts\experiments\b96hp-mobilenet-r4-s102\config.json | D:\Sutanu_WorkSpace\BreakHis\checkpoint\binary\all\mobilenet_v3_small\b96hp-mobilenet-r4-s102\train.pth |
