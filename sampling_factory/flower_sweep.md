# Flower experiments after the 80.65% baseline

Run all commands from the repository root in PowerShell. Use the same
local image release, fold assignments and environment as in [team_800.md](team_800.md).
First reproduce the two 800-epoch baseline checkpoints and their multiscale
evaluation as described there. The commands below use the original training
photos, the team's 4,000 pseudo-labelled crops and earlier fold-safe proposals
in `flower-atlas-train/pseudo_v2/exclude_0_*.csv`. Those proposal tables and
their images are local data prerequisites. The corresponding WIP preparation
scripts live under `baseline_experiments`. No external weights are loaded.

~~~powershell
$py = ".venv/Scripts/python.exe"
$env:OPENBLAS_NUM_THREADS = "2"
$env:OMP_NUM_THREADS = "3"
& $py -m sampling_factory.flower_sweep resize160 --size 160 --epochs 100
& $py -m sampling_factory.flower_sweep resize192 --start resize160 --size 192 --epochs 50 --batch 12 --steps 64 --lr 0.000035
& $py -m sampling_factory.sweep_pseudo prepare
& $py -m sampling_factory.sweep_pseudo first
& $py -m sampling_factory.sweep_report
& $py -m sampling_factory.sweep_queue
~~~

There are no automatic background services. The queue runs child processes
sequentially and records successful stages with a .done file in
`baseline_experiments/sweep_v2`. To reproduce a different configuration,
use a separate checkout or output directory. Resume checkpoints and
prediction caches assume unchanged inputs. A trusted local training
checkpoint is required when loading the full team optimizer state.

## What was compared

* Progressive resizing used 100 epochs at 160 pixels and 50 at 192.
  The second stage started from the best first-stage checkpoint.
* Pseudo labelling scored 18,703 candidates using the parallel and residual
  classifiers on four views. It checked the parent bouquet's fold and
  composition and retained soft targets. An updated student joined the
  second labelling round. The paired 30-epoch runs used the same seed,
  sampler, optimizer and supervised images as the control.
* A two-view attention model learned a crop center from the global
  feature map and encoded the detail crop with shared weights.
* Thirty local ridge classifiers each covered five overlapping classes.
  A leave-one-out nearest-neighbor confusion matrix on training embeddings
  determined the groups. Soft routing preserved probability mass.
* ArcFace, supervised contrastive loss and batch-hard triplet loss were
  tested separately, in addition to nearest neighbors and class centroids.
* Matched 60-epoch pilots compared a ResNet, a channel-attention ResNet,
  a wider residual network and a small ConvNeXt. SimCLR, BYOL and DINO
  each received 384 pretraining updates on two views of fold-safe images,
  followed by the same 60-epoch wide-network training. These are pilot
  budgets. SimCLR, BYOL and DINO use small projection heads and two views.
* The original team schedule was also run for a linear attribute head
  and a ResNet with channel attention after every block. Each had
  800 epochs. Other trials compared EMA, stronger rotations, mixup,
  multiple views, prior adjustment and probability ensembles.
* The transfer check used separate 60-epoch Wide ResNets trained on the
  complement of each official fold. Raw and EMA weights from epoch 60
  were fixed in advance. This tests transfer of the inference rule to
  other trained models. It is not a cross-validated score of the
  800-epoch competition model.

## How to interpret the files

`final/scores.csv` ranks local candidates by mean recall across 30 classes.
The columns `standard` and `accuracy` are macro recall on the standard
subset and ordinary accuracy on the full fold, respectively.
`final/transfer.csv` holds the independent short-model comparisons.
`final/validation.csv` includes the old control and winning predictions
for each labelled image. `final/errors.csv` lists the remaining confusion
pairs. The scores are exploratory because models, epochs and inference
rules were compared repeatedly on fold 0.

The competition test set is read only for inference. Its labels are
unknown. `final/submission_local.csv` is never uploaded by these scripts.

## Results from 11 December 2026

The strongest fold-0 submission averages the baseline and SE classifiers
with equal weight. For each classifier, use its best and final checkpoint
with equal weight. Each checkpoint sees 24 views. Aggregate logits by the
median for the baseline and the mean for SE. Subtract 0.75 times the log
of original training class counts before softmax. Average the resulting
probabilities. The old winning recipe used mean logits and a factor of 0.25.

| Result | Fold-0 balanced accuracy |
|---|---:|
| Previous control | 80.65% |
| Same original backbone with revised aggregation | 81.56% |
| Standalone SupCon with three sizes | 81.25% |
| Original control with both progressive-resizing models | 80.83% |
| Long linear attribute model with best tested inference rule | 79.42% |
| Long SE model with best tested inference rule | 80.39% |
| Final two-architecture ensemble | **81.60%** |

The winner got 920 of 1,144 images correct. Compared with 921 for the
old control, it corrected 21 predictions and lost 22. Balanced accuracy
improved because it gives each class equal weight. Its paired stratified
bootstrap interval for the difference was approximately -0.15 to +2.08
percentage points before accounting for recipe selection. On the standard
subset the winner scored 68.71%, the simpler baseline recipe 69.43% and
the old control 68.84%.

A paired 30-epoch ordinary fine-tune peaked at 77.50% on a single view.
The two pseudo rounds peaked at 77.64% and 77.46%, the attention detail
model at 76.70%, ArcFace at 77.36%, batch-hard loss at 77.47% and SupCon
at 78.93%. These are training-log peak values. The short from-scratch
trials and SSL trials used substantially less compute than the 800-epoch
models. Local ridge experts beat their single-view-rule baseline with
eight-view prior correction on all three short Wide ResNet trials.
Mean balanced accuracy was 44.89% versus 43.61%. Applying experts to the
strong anchor gave 80.91%. The stronger prior and median rule alone gave
43.10% versus 43.60% for the original multiscale rule on those short
models. Transfer of the winning rule to an independent strong model or
the competition leaderboard remains unverified.

[Fold-0 candidates](fold0_sweep_results/scores.csv),
[transfer checks](fold0_sweep_results/transfer.csv),
[winning CSV](fold0_sweep_results/submission_local.csv) and
[simpler CSV](fold0_sweep_results/submission_single_backbone.csv).
Verified SHA-256 for the winning CSV is
`5760b61fb267875fa13d0ba660ee4bf6e4f45f87adf40d1fc645e6a4bb6f47d8`.
