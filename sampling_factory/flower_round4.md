# Flower classification, round 4

Balanced accuracy is mean recall across 30 classes. All strong models use the same 1,144 validation images from 439 bouquets in fold 0. The comparison table includes repeated controls and related blends. Recipe selection on these images makes the results exploratory.

| Evaluation | Round 3 | Round 4 | Correct | Standard subset | Test labels changed |
|---|---:|---:|---:|---:|---:|
| Fixed holdout | 82.76% | 82.97% | 937 | 70.74% | 5 |
| Group cross-fitting | 83.47% | 83.98% | 952 | 73.60% | 13 |

## Selected recipes

The [fixed-holdout CSV](round4_results/submission_fixed.csv) uses the same models as [round 3](flower_round3.md). Centre logits across classes before taking the median across 12 views per bilinear model. These views use three resolutions, the whole image and a 1.2x zoom, with horizontal mirrors. Subtract 0.75 times log training counts, apply softmax and average the two probability arrays. Give that mean and the previous 81.60% ensemble equal weights. This changed two mistakes into correct predictions. Applying the same median to the shorter Wide ResNet controls changed balanced accuracy by -0.005 and -0.141 percentage points on folds 1 and 2.

The [grouped CSV](round4_results/submission_crossfit.csv) averages probabilities with these weights.

* 51% goes to the extended calibration ensemble from round 3.
* 32% goes to the two bilinear networks adapted to additional labelled groups in round 3, averaged equally.
* 17% goes to the new texture models with attribute heads, averaged equally. Start from the best residual and linear multitask checkpoints. Fine-tune for 768 steps with class and source sampling, using only the 2,287 original training crops in this stage. Average 12 logits per model, subtract half the log training counts and apply softmax.

Cross-fitting uses labels from the other validation bouquets to fit each calibration or adaptation model. Each predicted bouquet is held out of its corresponding fit. Final test fits use all available labelled groups. Grouped evaluation improved seven predictions and lost two. The net five additional correct predictions came from the standard subset. Across the seven individual calibration partitions with the adapted networks held fixed, six differences were positive. Mean gain was 0.22 percentage points. The combined score uses averaged probabilities before classification. These partitions reuse the same images and cannot establish generalization on a new dataset.

[Paired comparisons](round4_results/paired.csv) use 5,000 bouquet bootstrap samples. Bounds and gains use fractional units and condition on the selected predictions. [Partition sensitivity](round4_results/sensitivity.csv) varies only the calibration split. [All scores](round4_results/comparison.csv) give differences relative to each experiment's own control. The older 60-epoch models on folds 1 and 2 test only the pooling and kernel methods. The centred feature classifier helped both short models and reduced performance on the strong fold-0 models.

## Reproduction

Use the local inputs, checkpoints and predictions from [round 3](flower_round3.md). Run from the repository root in PowerShell. Outputs live in `baseline_experiments/flower_local`. The two new GPU checkpoints are `residual_texture.pt` and `linear800_texture.pt`. With these checkpoints already present, append `--predict-only` to the first command to regenerate logits. The first and last Python commands suffice to reconstruct the selected CSVs from round 3 and the new attribute heads.

~~~powershell
$py = '.venv/Scripts/python.exe'
& $py -m sampling_factory.flower_attributes residual linear800
& $py -m sampling_factory.flower_local 0 1 2
& $py -m sampling_factory.flower_neighbors 0 1 2
& $py -m sampling_factory.flower_pool
& $py -m sampling_factory.flower_fusion4
& $py -m sampling_factory.flower_correction 0 1 2
& $py -m sampling_factory.flower_round4
& $py -m sampling_factory.flower_round4 --replay
~~~

The full comparison writes `submission_fixed.csv` and `submission_crossfit.csv`. Replay constructs `replay_fixed.csv` and `replay_crossfit.csv` directly from the selected components. Both pairs were byte-identical on the saved predictions. New training runs can vary with CUDA kernels and floating-point rounding.
