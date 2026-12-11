# Flower classification on fold 0

Run from the repository root in PowerShell with a CUDA build of PyTorch,
torchvision, pandas, NumPy and Pillow. Use the competition data in
`flower-atlas-train` and the team's `self_training/latest_pseudo` data.
The local runs used PyTorch 2.7.1+cu128 and seed 42. The standalone
helpers reconstruct the backbone and preprocessing from the team notebook.
Results can differ across environments.

```powershell
$py = ".venv/Scripts/python.exe"
$out = "baseline_experiments/team_800"
$common = @("--data-dir", "flower-atlas-train", "--workers", "0", "--mixup", "0.4",
    "--cutmix", "1.0", "--mixup-off-last", "60", "--label-smoothing", "0.1", "--epochs", "800")
& $py sampling_factory/train_multitask.py @common --head parallel --aux-weights "0,0,0" --output-dir "$out/parallel"
& $py sampling_factory/train_multitask.py @common --multitask --head residual-mlp --aux-weights "0.15,0.03,0.03" --output-dir "$out/residual"
& $py sampling_factory/evaluate_multitask.py flower-atlas-train "$out/evaluation" "$out/parallel" "$out/residual" --multiscale
```

Each run uses 2,287 original training images and 4,000 pseudo-labelled
examples. The convolutional backbone sees only the image. The residual
classifier also receives predicted probabilities for object type,
arrangement and difficulty. A conditioned linear classifier is available
with `--multitask --head linear` and a separate output directory.

The evaluator reads trusted local training checkpoints. Use a fresh
evaluation directory if images or preprocessing change. It caches logits
by model weights and resolution and checks image IDs on reuse.

* `best` selects the epoch by validation macro recall. `last` uses epoch 800.
* `both` averages their probabilities. `average` averages weights from
  epochs 725, 750, 775 and 800. `ensemble` averages across training runs.
* `views` averages logits for the original, two rotations and a zoom,
  each with and without a horizontal flip. `scales` repeats this at
  96, 112 and 128 pixels. The `prior` suffix subtracts 0.25 times the log
  of each class count in the original training split before softmax.

`scores.csv` ranks candidates by balanced accuracy (mean recall across
classes) on the same 1,144 fold-0 images used for checkpoint selection.
`standard` restricts that metric to the standard subset. Treat gains as
exploratory until checked on unseen data. The top row determines
`validation.csv`, `winner.npz` and `submission_local.csv`. No upload is performed.

## Local results

| Candidate | Fold-0 balanced accuracy |
| --- | ---: |
| Team reference from the tracked results | 78.38% |
| Parallel, epoch 695, one image | 78.72% |
| Residual, epoch 747, one image | 78.23% |
| Best residual with inference changes | 79.49% |
| Best two-architecture ensemble | 80.52% |
| Parallel, epochs 695 and 800, eight views, prior adjustment | 80.53% |
| Same parallel pair with three resolutions | **80.65%** |

The residual training log reported 78.44% at epoch 747. Re-evaluation
with the common inference settings yielded 78.23%. Small differences
appeared across BF16 evaluation batch sizes. The winning recipe got
921 of 1,144 images correct (80.51% ordinary accuracy) and 68.84%
balanced accuracy on the standard subset. The two-architecture ensemble
reached 69.27% on that subset.
