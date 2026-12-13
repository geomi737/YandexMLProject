# Flower classification, round 5

The metric is balanced accuracy across 30 classes on 1,144 fold-0 crops from
439 bouquets. Controls and checkpoints come from [round 4](flower_round4.md).

| Protocol | Control | Selected | Correct | Standard subset | Corrected / lost | Changed test labels |
|---|---:|---:|---:|---:|---:|---:|
| [Fixed holdout](round5_results/submission_resnet18_zoom_color_tta_source_gate_fixed_valBA83.07.csv) | 82.97% | 83.07% | 939 | 71.62% | 8 / 6 | 20 |
| [Group cross-fitting](round5_results/submission_resnet18_source_gated_texture_blend_bouquet_crossfit_valBA84.11.csv) | 83.98% | 84.11% | 953 | 73.50% | 3 / 2 | 3 |

The [comparison](round5_results/comparison.csv) contains 155 fixed and 229 grouped entries, including controls and several equivalent blends. Both winners were selected on the same fold used in prior rounds. Grouped calibration and adaptation can use labelled flowers from other validation bouquets. Each predicted bouquet is held out of its corresponding fit. Final grouped models use all available labelled groups for test inference.

The [paired intervals](round5_results/paired.csv) from 5,000 bootstrap samples of validation bouquets span −0.70 to +0.88 percentage points for the fixed change and −0.33 to +0.63 points for the grouped change. These intervals condition on the chosen predictions and omit model selection uncertainty. The grouped correction gained on five of seven [calibration partitions](round5_results/sensitivity.csv), averaging +0.061 points with other model components fixed. Its standard subset score fell from 73.60% to 73.50%. On the [short Wide ResNet controls](round5_results/transfer.csv), the fixed recipe lost 0.79 and 0.20 points on folds 1 and 2. Test labels are unknown.

## Reproduce the selected outputs

Use the local round-4 checkpoints and prediction caches, the original training crops, attributes and test template. Run in PowerShell from the repository root with the project's CUDA environment. Use a fresh output directory when changing model weights or image preprocessing. The caches check image identifiers and assume the same model inputs and weights.

~~~powershell
$py = ".venv/Scripts/python.exe"
& $py -m sampling_factory.flower_color --folds 0 1 2
& $py -m sampling_factory.flower_round5 --replay
~~~

Replay reconstructs both CSVs under `baseline_experiments/flower_round5` and measures fixed-recipe transfer on the two smaller control networks. When the comparison arrays exist it also checks all reconstructed probabilities and predicted labels against the saved recipes.

A logistic classifier learns the probability of the standard image source using only 2,287 original training images. It sees image dimensions, gradient statistics and colour histograms. At inference it uses pixels and dimensions alone. The correction equals the difference between the global and zoomed bilinear probability vectors multiplied by `sigmoid(4 * (p_standard - 0.5)) - 0.5`. Both recipes clip and renormalize the result.

* **Grouped** adds this correction to the previous 51/32/17 ensemble. The recipe is `domain5_source_texture_1.0`.
* **Fixed** combines the global model, median zoom predictions and the mean of predictions under seven lighting or sharpness settings. Each component is raised to power 1.4 and normalized separately. The weights are 37.5%, 37.5% and 25%. The final shift equals the corrected round-4 fixed probabilities minus their original values. The recipe is `sharp_all_1.4_source`.

## Full search

After the colour run, execute the following commands to compare the additional experiments. The last two commands reproduce the comparison and check the selected recipes. Large model weights and raw prediction caches stay in `baseline_experiments`.

~~~powershell
& $py -m sampling_factory.flower_domain5
& $py -m sampling_factory.flower_patches
& $py -m sampling_factory.flower_route5
& $py -m sampling_factory.flower_rerank
& $py -m sampling_factory.flower_tail se800 parallel
& $py -m sampling_factory.flower_attr_refit
& $py -m sampling_factory.flower_round5
& $py -m sampling_factory.flower_round5 --replay
~~~

Patch matching compares 5×5 grids of intermediate features with labelled examples. Pairwise ranking learns from the top five candidates on other bouquets. The two tail experiments train the final residual block and classifier for 448 steps on eight cached feature views using mixup. The attribute model adapts its full network for 256 steps per split with additional context from training bouquets. Each network uses five grouped validation fits and one fit for test inference. The comparison checks the saved training and query identifiers for all 18 fits.
