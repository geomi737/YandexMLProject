# Flower experiments with texture and grouped calibration

Run commands from the repository root with the Python environment used for
[the prior sweep](flower_sweep.md). The prior sweep checkpoints and prediction
arrays, train images, training bouquets, crop coordinates and test template are
local inputs. Use separate output folders for different datasets or weights.
Cached arrays assume the same images, models, transforms and folds.

## Reproduce the two main results

The fixed-holdout bilinear experiment starts from the best SE-ResNet checkpoint
in the previous run. It adds a learned projection to 40 channels in each of
three blocks and computes the covariance of spatial activations. A linear
classifier reads the upper triangles and adds its logits to the original
species head. Training uses random padding, balanced sampling by species and
image source, and an exponential moving average of weights.

~~~powershell
$py = ".venv/Scripts/python.exe"
$env:OPENBLAS_NUM_THREADS = "2"
& $py -m sampling_factory.flower_bilinear 0 --arch se800
~~~

For the stacked classifier, run the following additional stages. They combine
fixed image models, a classifier learned from feature correlations, alternative
image geometries, the two bilinear models and visual statistics of each crop.

~~~powershell
& $py -m sampling_factory.flower_bilinear 0 --arch parallel
& $py -m sampling_factory.flower_geometry 0
& $py -m sampling_factory.flower_covariance 0 parallel se800
& $py -m sampling_factory.flower_stacking full 0
~~~

The last command saves predictions to
`baseline_experiments/flower_stacking/full_fold0/stack_submission.csv`.
It trains the final calibration layer on all 1,144 fold-0 labels. For validation,
five outer splits keep every bouquet together. Three inner splits select the
calibration variant by class-balanced log loss. The base networks trained on
the 2,287 original examples outside fold 0 and their permitted training crops.
Prior model selection had already used fold 0. The score therefore remains an
exploratory estimate.

## Reproduce the additional comparisons

These stages reuse the earlier checkpoints, including the two 60-epoch Wide
ResNet models for folds 1 and 2. Those smaller models measure transfer of the
method. The 800-epoch networks were trained for fold 0 only.

~~~powershell
foreach ($fold in 1,2) {
    & $py -m sampling_factory.flower_bilinear $fold
    & $py -m sampling_factory.flower_covariance $fold "wide_f$fold"
    & $py -m sampling_factory.flower_geometry $fold
    & $py -m sampling_factory.flower_refit $fold --arch wide
    & $py -m sampling_factory.flower_stacking full $fold
}
foreach ($fold in 1,2,0) {
    & $py -m sampling_factory.flower_norm $fold
    & $py -m sampling_factory.flower_support $fold
    & $py -m sampling_factory.flower_stacking base $fold
}
foreach ($arch in "parallel","se800") {
    & $py -m sampling_factory.flower_refit 0 --arch $arch
    & $py -m sampling_factory.flower_refit 0 --arch $arch --bilinear --epochs 8
}
& $py -m sampling_factory.flower_views3
& $py -m sampling_factory.flower_repeat
& $py -m sampling_factory.flower_repeat --extra
& $py -m sampling_factory.flower_reliability
& $py -m sampling_factory.flower_round3
& $py -m sampling_factory.flower_compare
~~~

Each refit starts afresh from a compatible checkpoint. The fixed version sees
only the training split. The cross-fitted version adds four fifths of the
held-out groups while reserving the last fifth for evaluation. At inference
the refit uses all labelled groups. Expanded crops add 14% of the annotated
box size on each side inside the source image. Earlier logits regularize
the updated model.

The comparison script checks group separation, class probabilities and image
order. It estimates uncertainty by drawing 5,000 bootstrap samples of the 439
validation bouquets and recomputing the paired macro-recall difference.
Intervals describe these particular predictions. They omit uncertainty from
retraining and searching many recipes.

## Final results

| Protocol | Balanced accuracy | Correct | Standard subset |
|---|---:|---:|---:|
| Previous ensemble | 81.60% | 920/1144 | 68.71% |
| Same split, bilinear views | 82.76% | 935/1144 | 70.41% |
| Group cross-fitting with extra labels | 83.47% | 947/1144 | 72.40% |

The [same-split submission](round3_results/submission_same_split.csv)
averages the original ensemble with the mean of two bilinear networks.
Each uses epoch 24, sizes 96, 112 and 128, the full image and a 1.2x zoom
with their mirrors, then a 0.75 log-frequency correction. This is the first
row of the same_split experiment table. The same recipe improved the short
Wide ResNet controls by 6.47 and 4.49 percentage points on folds 1 and 2.
The strong models were only evaluated on fold 0.

The [cross-fitted submission](round3_results/submission_crossfit.csv) uses
75% of the extended calibration ensemble and 25% of the two adapted bilinear
networks. Each calibration mode uses seven grouped five-fold partitions
for evaluation. Final test predictions use one full fit per mode, with
all fold-0 labels available to the calibration layer. Each network refit
uses a single grouped five-fold split for validation and all 3,431 original
labels for its final model. The reported validation score uses only
predictions from fits excluding the corresponding bouquet. The underlying
800-epoch checkpoints had already been selected on fold 0. The earlier
83.14% nested calibration experiment was a separate candidate.

The reproducibility commands above create both CSVs under
`baseline_experiments/flower_round3/{same_split,crossfit}/submission_local.csv`.
The [comparison](round3_results/comparison.csv) lists every evaluated recipe
by fold and protocol. Class-balanced recall is the primary metric.
The paired bootstrap intervals in the saved tables are in fractional units.
