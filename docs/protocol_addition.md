# Addition to the rules, before the test part was opened

Written on 23 December 2026 and pushed before any model was run on a test wafer. [protocol.md](protocol.md) stays as it is, and so do the split, the training and the main number. This page adds one result and explains why it is needed.

## What was found

A review of the data found that WM-811K contains **some wafers twice, under neighbouring lot numbers**. The second map is almost the same, with a few more or fewer defective dies. A split by lot names cannot separate such a pair, and the search for identical maps does not find it. The dataset does not explain these pairs. That they are second recordings of the same wafer is a conclusion from three facts: the wafer number is equal, the lot numbers are close, and the maps are nearly equal.

protocol.md says that similar maps in different lots are possible and stay. It does not say how many there are, and its question about "lots they have never seen" is too generous for these wafers.

## The rule

A test wafer has a **near-copy** if a wafer in training or validation has the same wafer number, a lot number at most 3 away, the same map size, and more than 70% of the defective pixels in common. The [code](../src/wafer_vit/near_copies.py) uses only numbers and maps. No model takes part.

The limits were chosen on validation and training wafers. There, 477 of 34,295 validation wafers have a near-copy in training, and every one has the same label as its twin. For Center, 39% of the pairs with the same wafer number, the same map size and lots at most 3 apart share more than 70% of their defective pixels. Among pairs with another wafer number it is 0.03%. Edge-Ring is less clear, because complete rings always look alike: 2.0% against 1.0%. Some of its wafers are therefore on the list without being the same wafer.

## How many

**563 of the 5,106 test wafers with a defect** are on the list, and none without one: [near_copies.csv](results/near_copies.csv).

| Class | Test wafers | With a near-copy |
|---|---|---|
| Center | 859 | 398 (46%) |
| Donut | 111 | 3 (3%) |
| Edge-Loc | 1,038 | 57 (5%) |
| Edge-Ring | 1,936 | 24 (1%) |
| Loc | 719 | 26 (4%) |
| Near-full | 30 | 1 (3%) |
| Random | 174 | 48 (28%) |
| Scratch | 239 | 6 (3%) |

## What is added to the results

- **The same predictions are counted a second time without these wafers:** macro F1 of every model, and both comparisons with their intervals. The main number remains the one with all test wafers, and both stand next to each other.
- **The difference between the two is not the size of the leak**, because these wafers are also an easy kind. The CNN (seed 0) recognizes 100% of the Center wafers with a near-copy in validation, but also 98% of the others with the same map size. For ViT-8 it is 99.7% and 97%. Without the 477 wafers, validation macro F1 falls from 0.857 to 0.846 for the CNN and from 0.759 to 0.746 for ViT-8.
- If a comparison gives another verdict without these wafers, this is said wherever the comparison appears.

## Also made clear before the test

- **The 95% interval covers the choice of the test lots.** It covers neither the training data nor the random seed. With three seeds, a small difference between two models can be chance even if the interval does not contain 0. The lowest and highest seed are therefore shown with every macro F1.
- **"Opened once" is now enforced.** Everything is checked before the test part is opened, each model's predictions are kept, and after a crash no model runs a second time. The result names every start.
- **The best learning rate of the CNN is 0.003, the edge of the range.** As promised, the range is not extended.
- **Latency:** the tool waits until the Mac is cool before a block and does not give up. If low-power mode is on or the conditions cannot be read, it stops, because protocol.md has no rule for that. Every measurement stays in the raw file, also after a stop.
