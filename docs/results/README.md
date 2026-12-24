# All results

Every table on this page is generated from the raw files in this folder by `python -m benchmarks.report`. The rules are in [protocol.md](../protocol.md), written before the training, and in [protocol_addition.md](../protocol_addition.md), written before the test. Mean of three seeds means: the metric is calculated for each of the three trained models and then averaged. "Pattern" means one of the eight named classes. Wafers of the class "none" have failing dies too, but in no named pattern.

## Test part

34,592 wafers from 2,151 lots. The test part was opened once, on 24 December 2026 at 05:32 UTC, with all nine trained models. `test.json` names the only start and the version of the code.

<!-- metrics -->
| Mean of three seeds (lowest to highest) | Macro F1 | Accuracy | Weighted F1 | Balanced accuracy |
| --- | --- | --- | --- | --- |
| Always "none" | 0.102 | 0.852 | 0.784 | 0.111 |
| CNN | 0.866 (0.860 to 0.868) | 0.967 (0.965 to 0.968) | 0.968 (0.967 to 0.969) | 0.906 (0.898 to 0.910) |
| ViT-8 | 0.773 (0.770 to 0.777) | 0.943 (0.937 to 0.946) | 0.949 (0.944 to 0.952) | 0.827 (0.820 to 0.836) |
| ViT-4 | 0.762 (0.753 to 0.779) | 0.937 (0.935 to 0.940) | 0.943 (0.941 to 0.946) | 0.812 (0.795 to 0.827) |
<!-- end -->

### Comparisons

<!-- comparisons -->
| Difference in macro F1 | Measured | 95% interval | By the rule |
| --- | --- | --- | --- |
| ViT-8 minus CNN | -0.0923 | -0.1048 to -0.0810 | **CNN is better** |
| ViT-4 minus ViT-8 | -0.0109 | -0.0202 to -0.0016 | **ViT-8 is better** |
<!-- end -->

The interval comes from drawing whole test lots 2,000 times. It covers the choice of the lots, but neither the training data nor the random seed.

**The second comparison is a close call.** One of the three ViT-4 models scored higher than every ViT-8 model, and without the near-copies in the next section there is no clear difference.

### Without the near-copies

563 test wafers have a nearly identical map with the same wafer number in a neighbouring lot, in training or validation. They were probably recorded twice.

<!-- near_copies -->
| Macro F1, mean of three seeds (lowest to highest) | All 34,592 test wafers | Without the 563 near-copies |
| --- | --- | --- |
| Always "none" | 0.102 | 0.103 |
| CNN | 0.866 (0.860 to 0.868) | 0.851 (0.845 to 0.855) |
| ViT-8 | 0.773 (0.770 to 0.777) | 0.756 (0.751 to 0.762) |
| ViT-4 | 0.762 (0.753 to 0.779) | 0.746 (0.737 to 0.764) |
| ViT-8 minus CNN (95% interval) | -0.092 (-0.105 to -0.081), CNN is better | -0.095 (-0.109 to -0.083), CNN is better |
| ViT-4 minus ViT-8 (95% interval) | -0.011 (-0.020 to -0.002), ViT-8 is better | -0.009 (-0.019 to +0.000), no clear difference |
<!-- end -->

- **The CNN stays ahead** by practically the same distance.
- **The verdict for the patch size changes** from "ViT-8 is better" to "no clear difference". Both are said wherever this comparison appears.
- The lower scores are not the size of a leak, because these wafers are also easy ones. [protocol_addition.md](../protocol_addition.md) explains this.

### Two groups of lots

The dataset's authors labeled two groups of lots and call them "Training" and "Test". This project does not use their split, so both groups are in every part. **This table was made after the test and was not planned.** A review of the finished results asked for it.

<!-- groups -->
| Macro F1, mean of three seeds (lowest to highest) | Group "Training", 11,084 test wafers | Group "Test", 23,508 test wafers |
| --- | --- | --- |
| Share of "none" | 68% | 93% |
| CNN | 0.928 (0.921 to 0.933) | 0.747 (0.744 to 0.749) |
| ViT-8 | 0.845 (0.834 to 0.853) | 0.629 (0.621 to 0.641) |
| ViT-4 | 0.840 (0.833 to 0.851) | 0.617 (0.601 to 0.648) |
<!-- end -->

The CNN leads in both groups. The level is very different, and the share of "none" explains only a part of it: a score on this dataset depends strongly on which lots are tested.

### By class

<!-- classes -->
| F1, mean of three seeds | Test wafers | CNN | ViT-8 | ViT-4 |
| --- | --- | --- | --- | --- |
| Center | 859 | 0.888 | 0.863 | 0.873 |
| Donut | 111 | 0.845 | 0.784 | 0.799 |
| Edge-Loc | 1,038 | 0.790 | 0.737 | 0.681 |
| Edge-Ring | 1,936 | 0.969 | 0.950 | 0.947 |
| Loc | 719 | 0.717 | 0.616 | 0.587 |
| Near-full | 30 | 0.956 | 0.921 | 0.924 |
| Random | 174 | 0.898 | 0.905 | 0.905 |
| Scratch | 239 | 0.744 | 0.210 | 0.175 |
| none | 29,486 | 0.986 | 0.973 | 0.970 |
<!-- end -->

![F1 by class for the three models.](classes.png)

<!-- precision_recall -->
| Mean of three seeds | Precision CNN | Recall CNN | Precision ViT-8 | Recall ViT-8 | Precision ViT-4 | Recall ViT-4 |
| --- | --- | --- | --- | --- | --- | --- |
| Center | 0.832 | 0.951 | 0.819 | 0.918 | 0.807 | 0.953 |
| Donut | 0.791 | 0.907 | 0.694 | 0.904 | 0.753 | 0.853 |
| Edge-Loc | 0.738 | 0.849 | 0.691 | 0.793 | 0.597 | 0.793 |
| Edge-Ring | 0.966 | 0.972 | 0.943 | 0.957 | 0.935 | 0.960 |
| Loc | 0.708 | 0.732 | 0.589 | 0.648 | 0.541 | 0.648 |
| Near-full | 0.956 | 0.956 | 0.894 | 0.956 | 0.905 | 0.944 |
| Random | 0.853 | 0.948 | 0.878 | 0.935 | 0.887 | 0.925 |
| Scratch | 0.655 | 0.862 | 0.148 | 0.375 | 0.127 | 0.283 |
| none | 0.993 | 0.978 | 0.987 | 0.960 | 0.987 | 0.953 |
<!-- end -->

### Localized patterns

[protocol.md](../protocol.md) names these three as the patterns that smaller patches might help.

<!-- local -->
| Recall, mean of three seeds (95% interval) | CNN | ViT-8 | ViT-4 |
| --- | --- | --- | --- |
| Edge-Loc | 0.849 (0.826 to 0.872) | 0.793 (0.766 to 0.818) | 0.793 (0.765 to 0.819) |
| Loc | 0.732 (0.695 to 0.766) | 0.648 (0.606 to 0.687) | 0.648 (0.607 to 0.685) |
| Scratch | 0.862 (0.820 to 0.900) | 0.375 (0.303 to 0.451) | 0.283 (0.236 to 0.327) |
<!-- end -->

<!-- recall -->
| Recall difference in points (95% interval) | ViT-8 minus CNN | ViT-4 minus ViT-8 |
| --- | --- | --- |
| Center | -3.3 (-5.1 to -1.6) | +3.5 (+2.3 to +5.0) |
| Donut | -0.3 (-5.3 to +5.7) | -5.1 (-8.8 to -1.0) |
| Edge-Loc | -5.7 (-7.7 to -3.6) | +0.0 (-1.9 to +1.9) |
| Edge-Ring | -1.5 (-2.7 to -0.4) | +0.2 (-0.6 to +1.0) |
| Loc | -8.3 (-11.6 to -5.3) | -0.0 (-2.8 to +2.7) |
| Near-full | +0.0 (-4.5 to +4.8) | -1.1 (-5.3 to +2.8) |
| Random | -1.3 (-6.2 to +2.8) | -1.0 (-4.2 to +2.0) |
| Scratch | -48.7 (-56.0 to -41.5) | -9.2 (-15.7 to -3.2) |
| none | -1.8 (-2.3 to -1.4) | -0.7 (-1.0 to -0.4) |
<!-- end -->

The second table contains nine intervals per comparison. One of them can miss 0 by chance, so a single class is a hint and not a result.

### Mistakes

<!-- missed -->
| Classified as "none", mean of three seeds | Test wafers | CNN | ViT-8 | ViT-4 |
| --- | --- | --- | --- | --- |
| Center | 859 | 16 (1.8%) | 47 (5.5%) | 24 (2.8%) |
| Donut | 111 | 0 (0.0%) | 0 (0.0%) | 1 (0.6%) |
| Edge-Loc | 1,038 | 79 (7.6%) | 107 (10.3%) | 119 (11.5%) |
| Edge-Ring | 1,936 | 21 (1.1%) | 36 (1.9%) | 22 (1.1%) |
| Loc | 719 | 66 (9.2%) | 82 (11.4%) | 92 (12.8%) |
| Near-full | 30 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| Random | 174 | 1 (0.4%) | 0 (0.0%) | 0 (0.2%) |
| Scratch | 239 | 21 (8.9%) | 100 (42.0%) | 109 (45.7%) |
| **All patterns** | 5,106 | **204 (4.0%)** | **372 (7.3%)** | **367 (7.2%)** |
<!-- end -->

<!-- confusions -->
| Confused with each other, wafers, mean of three seeds | CNN | ViT-8 | ViT-4 |
| --- | --- | --- | --- |
| Edge-Loc and Loc | 72 | 96 | 97 |
| Edge-Loc and Edge-Ring | 60 | 83 | 94 |
| Loc and Scratch | 32 | 103 | 99 |
| Center and Loc | 57 | 30 | 35 |
| Donut and Loc | 18 | 31 | 26 |
| Edge-Loc and Scratch | 7 | 16 | 19 |
<!-- end -->

| | |
|---|---|
| ![Confusion matrix of the CNN.](confusion-cnn.png) | ![Confusion matrix of ViT-8.](confusion-vit-8.png) |
| ![Confusion matrix of ViT-4.](confusion-vit-4.png) | |

## Training

<!-- search -->
| Validation macro F1, seed 0 | Learning rate 0.0003 | Learning rate 0.001 | Learning rate 0.003 |
| --- | --- | --- | --- |
| CNN | 0.8153 | 0.8517 | **0.8568** |
| ViT-8 | 0.7556 | **0.7592** | 0.7449 |

The best learning rate of CNN is at the edge of the range. As the rules say, the range was not extended, so a better value may lie outside.
<!-- end -->

<!-- runs -->
| Model | Seed | Best epoch of 20 | Validation macro F1 | Test macro F1 | Training time, while the Mac was in use |
| --- | --- | --- | --- | --- | --- |
| CNN | 0 | 19 | 0.8568 | 0.8604 | 10 min |
| CNN | 1 | 18 | 0.8617 | 0.8683 | 16 min |
| CNN | 2 (published) | 17 | 0.8706 | 0.8682 | 10 min |
| ViT-8 | 0 | 19 | 0.7592 | 0.7697 | 15 min |
| ViT-8 | 1 | 14 | 0.7615 | 0.7773 | 11 min |
| ViT-8 | 2 (published) | 15 | 0.7688 | 0.7731 | 10 min |
| ViT-4 | 0 | 18 | 0.7503 | 0.7535 | 66 min |
| ViT-4 | 1 (published) | 17 | 0.7773 | 0.7787 | 71 min |
| ViT-4 | 2 | 17 | 0.7641 | 0.7552 | 69 min |
<!-- end -->

![Validation macro F1 by epoch for all nine runs.](curves.png)

- Weight decay applies to the weights of convolutions and linear layers, and not to biases, normalization layers, the [CLS] token and the positions. The protocol gives only the value.
- Training times are no comparison of the models: other programs were running, and the Mac has no fan.
- **One run was interrupted.** After epoch 7 of ViT-4 with seed 0, macOS ended the process, because PyTorch held more memory of the GPU after every epoch. It was continued from the saved state with a version that gives the memory back. The calculation is the same, and the file of this run names both versions.
- The six runs of the search were started from commit `0c42369`. Their files name `8b9fae2`, because the version was read at the end of a run at that time. The code in `src/` is the same in both. Later runs record the version at the start.

## Latency

Main tables: [README](../../README.md#latency-on-a-laptop-cpu). The state of the Mac was read before every block and after every measurement: mains power, low-power mode and heat, and for each measurement the share of CPU time on performance cores. All of it is in the raw file.

<!-- rejected -->
| Model | Measurements used | Rejected and repeated | Reasons |
| --- | --- | --- | --- |
| CNN | 12 | 0 | none |
| ViT-8 | 12 | 0 | none |
| ViT-4 | 12 | 0 | none |
<!-- end -->

## Data

<!-- resizing -->
| Class | Wafers larger than 64 dies on one side | Defective dies lost, all wafers | Defective dies lost, only the larger wafers |
| --- | --- | --- | --- |
| Center | 3.2% | 2.8% | 48.4% |
| Donut | 6.1% | 3.2% | 16.0% |
| Edge-Loc | 3.8% | 3.8% | 38.8% |
| Edge-Ring | 14.6% | 14.3% | 55.6% |
| Loc | 6.9% | 5.0% | 46.9% |
| Near-full | 0.7% | 0.8% | 27.1% |
| Random | 2.3% | 5.0% | 55.4% |
| Scratch | 15.5% | 14.4% | 51.7% |
| none | 0.9% | 0.6% | 35.2% |
<!-- end -->

`lots.csv` gives the part of every lot with a labeled wafer. Six lots are called "removed", because all their labeled wafers have an identical map in another part. Nine lots are called "train" although no wafer of them was used: they contain only "none", which is limited in training. The table in the README does not count these 15 lots.

## Files

| File | Content |
|---|---|
| `test.json` | All metrics of the nine models on the test part, comparisons, and when the test part was opened. `defective` means a wafer with a named pattern, and `normal` the class "none" |
| `test_predictions.csv` | Lot, label and the nine predictions for every test wafer. `row` is the position in the original file, starting at 0; the classes are 0 Center, 1 Donut, 2 Edge-Loc, 3 Edge-Ring, 4 Loc, 5 Near-full, 6 Random, 7 Scratch, 8 none |
| `near_copies.csv` | Test wafers with a near-copy in training or validation, and the copy |
| `runs/` | Settings, versions and every epoch of all training runs |
| `latency.jsonl`, `latency_environment.json` | Every latency sample with the conditions, also rejected ones |
| `latency.csv` | Median and percentiles of these samples |
| `dataset.json`, `lots.csv` | Facts about the dataset, and the part and the authors' group of every labeled lot |
| `parity.json` | Differences between the ViT and torchvision |
