# Research documents

[Documentation map](../README.md)

| Active document | Purpose |
| --- | --- |
| [Milestone tracker](MILESTONE_TRACKER.md) | Current status, completion targets, next actions and verification |
| [Milestone 1 specification package](../specs/m1/README.md) | Completed foundation contract, checklists and acceptance evidence |
| [Milestone 2 specification package](../specs/m2/README.md) | Dense/conventional baseline master, five ordered checklists, tracker and alignment review; M2.1-M2.2 planning/initialization implemented, scientific fitting pending |
| [Simple experiment milestones](EXPERIMENT_ROADMAP.md) | Current implementation progress and experiment checklist |
| [End-to-end research guide](Breast_Histopathology_Pruning_End_to_End_Research_Guide.md) | Scientific objectives, proposed mechanism, baselines and research questions |

For execution, use [Run and compare experiments](../guides/EXPERIMENTS.md) and
the [config reference](../guides/EXPERIMENT_CONFIG.md).


[Model-specific M2.4 training recipes and tracking](M2_TRAINING_RECIPES.md) records
the searched parameters, Internet sources, validation-only selection policy,
revised matched controls and session budget. Use its HTML/CSV ledger links to see
which configuration belongs to which model and situation.


[M2 baseline results and frontier review](M2_RESULTS_REVIEW.md): verified validation-only CPU-primary comparisons, learning-curve review and M3 handoff.


Current experiment: [above-90% pretrained baseline improvement](BASELINE_IMPROVEMENT.md). The retained-parent M2 comparisons, CPU/CUDA profiles and M3 handoff are complete.


[Simple baseline results in Markdown](BASELINE_RESULTS.md) summarizes the retained models, pruning accuracy, latency and training settings.

[M3 vulnerability pilot review](M3_RESULTS_REVIEW.md): all seven steps verified; 96 output-ablation probes, group damage, importance comparisons, seed stability and figures. No persistent patient-specific post-recovery vulnerability or method benefit is established.

[M4 results review](M4_RESULTS_REVIEW.md): all six substeps verified; 40 comparison cells, 120 unique short-adaptation candidates and 10 recovery fits, with CPU/CUDA profiles and figures. No repeatable proposed-method advantage is established. See [implementation progress](M4_PROGRESS.md) and the [run/verification guide](../guides/M4_EXPERIMENTS.md).

[M5 final results and conclusions](M5_RESULTS_REVIEW.md): all six steps verified for 22 frozen models, 1,229 test images in 11 groups, paired uncertainty and three CPU/GPU timing sessions. The final test set has now been evaluated without retuning. See [M5 progress and reproduction commands](M5_PROGRESS.md). Additional folds and external replication were not performed.
