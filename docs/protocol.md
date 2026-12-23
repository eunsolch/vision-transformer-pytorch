# How the models are trained, compared and measured

Written on 23 December 2026 and pushed before the first training on real wafers. It is not changed afterwards. What turns out differently is reported in the results.

## Questions

1. How well do a compact CNN and a compact Vision Transformer recognize defect patterns in **manufacturing lots they have never seen**?
2. What do smaller patches, 4x4 instead of 8x8, bring and cost?

## Data

- **Source:** WM-811K, the original file of the MIR Lab, checked by SHA-256. [dataset.json](results/dataset.json) describes it.
- **Used:** the 172,950 labeled wafers. The 638,507 unlabeled ones are not treated as normal and not used at all.
- **Input:** each map is padded to a square and resized to 64x64 with nearest neighbor. Three channels say for every pixel: outside the wafer, normal die, defective die.
- **Parts:** 60% training, 20% validation, 20% test, by whole lots. The rarest classes are shared out first. [lots.csv](results/lots.csv) lists every lot.
- **Identical maps**, also rotated or mirrored: a training wafer is removed if its map exists in validation or test, and a validation wafer if its map exists in test. Similar but not identical maps in different lots are possible and stay.
- **Imbalance:** validation and test keep the natural distribution. In training only, "none" is limited to 30,000 wafers, and each class is weighted by one over the square root of its size.

This is not the split of the dataset's authors, and results cannot be compared with papers that split differently, above all not with random splits of single wafers.

## Models

| Name | What | Parameters |
|---|---|---|
| Majority | Always answers "none" | 0 |
| CNN | Four convolutions with BatchNorm and ReLU, 32 to 256 channels | 391,209 |
| ViT-8 | Patch size 8, 64 patches, width 96, depth 4, 4 heads | 473,289 |
| ViT-4 | The same with patch size 4, 256 patches | 477,897 |

ViT-4 differs from ViT-8 in the patch projection and in the number of positions, and in nothing else.

## Training, the same for all

AdamW, weight decay 0.05, 20 epochs, batches of 256, linear rise over 5% of the steps and then a cosine down to zero, gradients limited to norm 1. Each wafer appears in a random one of its eight orientations. For the same seed, every model sees the same wafers in the same order.

- **Learning rate:** 0.0003, 0.001 and 0.003 are tried for the CNN and for ViT-8 with seed 0. The highest validation macro F1 decides, and the smaller rate if two are equal. If the best is at the edge of this range, the range is not extended, and this is said. ViT-4 takes the rate of ViT-8.
- **Final runs:** seeds 0, 1 and 2. The run of the search with seed 0 counts as the first of them.
- **Epoch:** the one with the highest validation macro F1 is kept.
- **Repeats:** a run is repeated only after a crash. A run that learns badly stays in the results.

Nothing else is tuned.

## Test

**The test part is opened once,** by one command, for all nine models, after all training is finished.

- **Main number:** macro F1, as the mean of three seeds with the lowest and highest. Every class counts the same, whether it has 30 test wafers or 29,000.
- **Also reported:** accuracy, weighted F1, balanced accuracy, precision, recall and F1 per class, the confusion matrix, defects classified as "none" (missed), and "none" classified as a defect (false alarms).
- **Comparison:** the difference in macro F1, averaged over the seeds. Its 95% interval comes from drawing whole test lots 2,000 times. **"Better" is only written if the interval does not contain 0.** Otherwise: "no clear difference".
- **Small patterns:** Edge-Loc, Loc and Scratch are named here as the localized patterns that smaller patches might help. Their recall is reported with intervals. With nine classes, one interval may miss 0 by chance, so single classes are a hint and not a result.
- **Published weights:** for each model the seed with the highest validation macro F1.

## CPU latency

- **Machine:** Apple M2 with 8 GB, no fan, PyTorch on the CPU, 4 threads.
- **Measured:** from the 64x64 maps in memory to the class numbers, for 1 and for 32 wafers. Reading and resizing the original map is not included.
- **Order:** six rounds, each with a different order of the three models. Every model starts as a new process in every round, runs 10 times without timing and then 20 times with timing. That gives 120 samples per cell.
- **Conditions:** mains power, no low-power mode, thermal state "nominal" before each block. A measurement is repeated only if the Mac was not on mains power, the thermal state was "serious", or less than 90% of the CPU time was spent on performance cores. The measured time plays no part. Rejected samples stay in the raw file.
- **"Faster" is only written** if it is true in all six rounds.
- **Complexity** is calculated separately and never mixed with measured times.
