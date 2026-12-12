# Running and inspecting M4

The M4 runner executes the complete bounded development study: iterative
physical candidates, conventional and constrained references, the proposed
group-damage score, gradient/trace-criterion adaptations, seed/backbone repeats,
full recovery and targeted ablations. The final test set is excluded.

From the codebase directory:

```powershell
.\.venv313\Scripts\python.exe -B -u tools\run_m4.py --all
```

Completed candidate files and recovered models are verified and reused. An
interrupted full recovery resumes from its last committed epoch, restoring
optimizer, scheduler and random states. A source/configuration mismatch stops
the runner rather than mixing different experiments. A fresh independent study
needs a new registered study directory; preserve the existing frozen outputs.

## Progress and results

Outputs live beside the dataset/codebase:
`D:\Sutanu_WorkSpace\BreakHis\experiment\m4-comparison-20261206`.

- `progress.json`: current candidate/recovery phase and active model/seed.
- `config.json`: frozen matrix, budgets, constraints and comparator deviations.
- `environment.json`: installed versions and configured runtime settings.
- `candidates/`: short-adaptation predictions, measured CPU/GPU profiles,
  physical checkpoints, dependency indices and reset-source hashes.
- `results/<model>-s<seed>-<variant>/`: exact configuration, full history,
  recovered result and encoded model path. Final `evaluation.json` adds verified
  feasibility for each latency target.
- `review.json`, `RESULTS.md`, `m5_handoff.json`: written by the final audit.
- `verification/`: step checks and output hashes. `completion.json` is published
  only after the complete expected matrix passes saved-artifact verification.

An infeasible search retains a dense reference for context. That reference is
not a successful pruned model and its accuracy must not be presented as one.

To view the current background run log:

```powershell
Get-Content "D:\Sutanu_WorkSpace\BreakHis\experiment\m4-comparison-20261206\run-resumed.log" -Tail 10 -Wait
```

Ctrl+C stops the log viewer without stopping the training process. The runner
supports an `experiment/m4-comparison-20261206/PAUSE` file to stop at a committed
work boundary. It uses eight-hour sessions with one-hour rests.

## Saved-result verification

After the run has finished:

```powershell
.\.venv313\Scripts\python.exe -B tools\run_m4.py --verify-only
.\.venv313\Scripts\python.exe -B tools\build_m4_figures.py
```

The first command rechecks hashes, expected cells, candidate/recovery budgets,
prediction-derived metrics, shortlist choices, topology/state shapes, selected
epochs and separate CPU/GPU profiles. It performs no new image inference.
The second renders figures and a recovery/ceiling-effect addendum from verified
saved results.

## Loading a recovered model

M4 checkpoints contain their dynamic topology and channel lineage, including
ranking provenance. Use the M4 loader with a path from `evaluation.json`:

```python
import torch
from tools.m4_engine import from_payload

payload = torch.load(model_path, map_location="cpu", weights_only=False)
model = from_payload(payload, device="cpu").eval()
```

Files ending in `--retrained.pth` are selected full-recovery models. The
recovery starts from the saved short-adapted candidate. The `training_recipe`
records the parent optimizer settings; its pretrained flag describes the
original dense fit. `recovery_epochs` records the ten-epoch recovery budget.
The
`pNNNNbp` tag encodes the fraction of removed dependency-group channel widths
in basis points. It is distinct from parameter sparsity, which is saved with
the physical parameter count, MAC estimate and model-file size.

See [M4 progress](../research/M4_PROGRESS.md) for the A–F and ablation labels.
