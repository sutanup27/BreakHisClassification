# M3 — malignant-group vulnerability pilot

Development-only, pooled BreaKHis; four frozen dense parents, 96 output-channel ablation probes. No final test inference.

Each candidate resets its parent. Post-adaptation damage is relative to a matching 16-step no-ablation control. Loss is averaged within magnification, then filename group, then class. Positive loss delta means harm; negative values remain in all outputs.

| Model | Phase | Probes | Mean malignant loss delta | Mean worst-quarter loss delta | Mean benign loss delta | Correct-to-incorrect malignant group events |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| vgg | before | 48 | 0.190592 | 0.256133 | 0.286682 | 18 |
| vgg | after | 48 | 0.005344 | 0.026799 | 0.016143 | 0 |
| resnet18 | before | 48 | 0.031521 | 0.109900 | 0.313715 | 1 |
| resnet18 | after | 48 | 0.002017 | 0.039893 | 0.015954 | 0 |

Group-flip events repeat across probes and are not independent patients. Correlations use six candidates per parent/site; interpret descriptively.

## Repeatability

- vgg: mean pre-adaptation seed rank correlation 0.44305555555555554; mean worst-quarter overlap 0.546.
- resnet18: mean pre-adaptation seed rank correlation 0.23472222222222225; mean worst-quarter overlap 0.321.

## Interpretation and M4 handoff

These measurements describe whether and where small output ablations concentrate damage. A larger tail than mean alone does not establish a new finding; inspect its absolute size, group flips and cross-seed stability. Mixed or weak repeatability is a negative/limited finding, not evidence for a successful protective method.

M4 should test group-tail-aware channel selection against magnitude, gradient and malignant-class weighting under identical budgets. Do not tune a method solely to these thirteen validation filename groups. Use training-group probes for method scores and development data for selection.

Limitations: four sites per backbone; two fractions (6.25%, 12.5%); output masking rather than physical surgery; first-order weight Taylor proxy; one random ranking per site; only two seeds; short 16-step adaptation; filename groups rather than independently verified clinical identities. No statistical significance, pathology mechanism, or deployment speedup is claimed.

[Configuration](../../../experiment/m3-vulnerability-20261206/config.json) · [Group damage](../../../experiment/m3-vulnerability-20261206/group_damage.json) · [Importance analysis](../../../experiment/m3-vulnerability-20261206/importance_analysis.json) · [Seed stability](../../../experiment/m3-vulnerability-20261206/seed_stability.json) · [Magnification analysis](../../../experiment/m3-vulnerability-20261206/magnification_analysis.json)

## Observed findings

- Two magnitude-ranked VGG seed-102 probes at `backbone.relu5` flipped all nine malignant groups before adaptation. The same failure did not occur for seed 103. These are class-wide failures in that fit, rather than evidence that a repeatable small patient subgroup is uniquely vulnerable.
- One ResNet18 seed-102 Taylor-ranked 12.5% probe at `layer1.1` flipped one malignant group (`14-15792`) immediately. This was not a stable group-flip finding across seeds.
- After 16 equal adaptation steps, all nine malignant groups were correctly classified in every probe for both models, as in their matching no-ablation controls. Some loss/probability damage remained, so zero group flips does not mean zero damage or perfect image accuracy.
- The current evidence does not establish persistent, repeatable malignant-patient-specific damage after recovery. M4 should treat the proposed mechanism as a hypothesis to test, not a benefit already demonstrated.

## Scope and reproduction

The nine malignant groups and four benign groups are filename-derived. The worst-quarter summary uses three malignant groups (ceiling of 25% of nine). Calibration selects two training images per available group/magnification bucket; no validation images enter gradient scoring or adaptation. Taylor scores use group-balanced training cross-entropy gradients and output-filter weights, not activation Taylor scores. Importance correlations pool six candidates per site (two fractions and three rankings) and cannot establish a causal effect independent of removal size.

Run `python -B -u tools/run_m3.py --all` to verify inputs and reuse completed probes. Run `python -B tools/build_m3_figures.py` to regenerate saved-data figures. Each numbered step has an output-hash verification record under `verification/` in the experiment directory. The M2 checkpoints and reserved final test set were not modified.

## Figures

![Average and concentrated damage](../../../experiment/m3-vulnerability-20261206/figures/damage.png)

![Malignant-group damage across seeds](../../../experiment/m3-vulnerability-20261206/figures/groups.png)
