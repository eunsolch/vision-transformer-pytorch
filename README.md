# Vision Transformer for Semiconductor Wafer Defect Pattern Classification

[![CI](https://github.com/eunsolch/vision-transformer-pytorch/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/eunsolch/vision-transformer-pytorch/actions/workflows/ci.yml?query=branch%3Amain)

A Vision Transformer (ViT) and a CNN, both compact, learn to recognize eight defect patterns on real wafer maps from the public dataset WM-811K. The ViT is checked against torchvision at every stage. The questions behind the project: **how well do such models work on production lots that were not used for training, and what do smaller patches bring and cost?**

A wafer is a round disc of silicon with many chips, called dies. A lot is a group of up to 25 wafers that are produced together.

This is an independent portfolio project for learning and engineering. It is not original research and not a product, it does not claim a state-of-the-art result, and it is not maintained continuously.

![Nine wafer maps, one per class: Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch and none.](docs/results/examples.png)

## Results at a glance

**The CNN is clearly better than this small Vision Transformer, and smaller patches did not help.** The numbers come from 34,592 test wafers in 2,151 production lots that were not used for training. This test part was opened once, after all models were finished.

<!-- overview -->
| Mean of three seeds | Parameters | Accuracy | Macro F1 (lowest to highest seed) | Patterns called "none" | "none" called a pattern | One wafer on the CPU |
| --- | --- | --- | --- | --- | --- | --- |
| Always "none" | 0 | 85.2% | 0.102 | 100% | 0% |  |
| CNN | 391,209 | 96.7% | **0.866** (0.860 to 0.868) | 4.0% | 2.2% | 0.7 ms |
| ViT-8 | 473,289 | 94.3% | **0.773** (0.770 to 0.777) | 7.3% | 4.0% | 0.8 ms |
| ViT-4 | 477,897 | 93.7% | **0.762** (0.753 to 0.779) | 7.2% | 4.7% | 1.8 ms |
<!-- end -->

- **Accuracy alone would mislead.** Always answering "none" is right for 85% of the wafers and finds no pattern at all. Macro F1 is the mean of the F1 scores of all nine classes, so rare patterns count as much as common ones.
- **CNN against ViT-8:** the CNN's macro F1 is 0.092 higher (95% interval 0.081 to 0.105).
- **Scratches make most of the difference.** The CNN finds 86% of them, ViT-8 only 38%. This one class causes 64% of the gap, but the CNN also leads without it, with 0.881 against 0.844.
- **ViT-4 against ViT-8:** smaller patches cost 0.011 (0.002 to 0.020). This is a close call: without the test wafers that have a [near-copy](#data), there is no clear difference. ViT-4 also needs 2.35 times as long for one wafer.
- **CPU speed:** for a single wafer the CNN is the fastest. For 32 wafers at once, ViT-8 is 2.8 times as fast as the CNN.
- **0.866 is not a promise for any new lot.** In one of the two groups of lots in this dataset the CNN reaches 0.93, in the other 0.75 ([limits](#limits)).

The tables are generated from the [raw results](docs/results), and [tests](tests/test_results.py) recompute them and the numbers in this text.

## Why wafer maps

Before a finished wafer is cut into chips, every die on it is tested, and the map shows which ones failed. The pattern of the failures helps engineers to find the cause [[1]](#references). Sorting many maps by hand is slow. WM-811K has 811,457 wafers, and almost four out of five were never labeled.

**This project only names the pattern.** It does not find the cause, and nothing here shows a higher yield or a use in production.

## How it works

```mermaid
flowchart LR
    data["172,950 labeled<br/>wafer maps"] --> split["Split by lot,<br/>resized to 64x64"]
    split --> train["Training<br/>45,251 wafers"]
    split --> validation["Validation<br/>34,295 wafers"]
    split --> test["Test<br/>34,592 wafers"]
    train --> models["CNN, ViT-8<br/>and ViT-4,<br/>three seeds each"]
    validation -- "learning rate,<br/>best epoch" --> models
    models --> result["One evaluation<br/>of all models"]
    test --> result
    models --> latency["CPU latency"]
    result ~~~ space[" "]
    style space fill:none,stroke:none
```

ViT-8 and ViT-4 are the same Vision Transformer [[3]](#references) with patches of 8x8 and 4x4 pixels. The CNN has four 3x3 convolutions with BatchNorm and ReLU, from 32 to 256 channels, with max pooling between them and an average over the image at the end. The Vision Transformer:

```mermaid
flowchart LR
    map["Wafer map<br/>3 x 64 x 64"] --> patches["64 or 256 patches,<br/>each mapped to 96 numbers"]
    patches --> tokens["[CLS] token in front,<br/>learned positions added"]
    tokens --> attention
    subgraph block ["Encoder block, four times"]
        direction TB
        attention["LayerNorm, attention with 4 heads,<br/>add the input"] --> mlp["LayerNorm, MLP with 384 units and GELU,<br/>add the input"]
    end
    mlp --> norm["LayerNorm<br/>of the [CLS] token"] --> classes["Scores for<br/>9 classes"]
    classes ~~~ space[" "]
    style space fill:none,stroke:none
```

## Data

<!-- dataset -->
| Class | Labeled wafers | Share | Training | Validation | Test |
| --- | --- | --- | --- | --- | --- |
| Center | 4,294 | 2.48% | 2,574 | 859 | 859 |
| Donut | 555 | 0.32% | 333 | 111 | 111 |
| Edge-Loc | 5,189 | 3.00% | 3,098 | 1,031 | 1,038 |
| Edge-Ring | 9,680 | 5.60% | 5,791 | 1,936 | 1,936 |
| Loc | 3,593 | 2.08% | 2,147 | 719 | 719 |
| Near-full | 149 | 0.09% | 85 | 28 | 30 |
| Random | 866 | 0.50% | 513 | 172 | 174 |
| Scratch | 1,193 | 0.69% | 710 | 238 | 239 |
| none | 147,431 | 85.24% | 30,000 | 29,201 | 29,486 |
| **All** | **172,950** |  | **45,251** | **34,295** | **34,592** |
| Lots | 10,762 |  | 6,449 | 2,147 | 2,151 |
<!-- end -->

**Only labeled wafers are used.** The other 638,507 are not treated as normal ones. The original file is checked by SHA-256 and read as plain data. The pickle file in the same archive could run code when opened, so it stays closed.

**No lot is on two sides.** Wafers of one lot went through the machines together and look alike. A random split of single wafers would put such siblings into training and test, and measure how well a model remembers lots. This is also not the split of the dataset's authors, so the scores cannot be compared with papers that split differently.

**Identical maps are removed.** 6,534 labeled wafers have an identical twin, counting rotated and mirrored maps, and almost always it is in another lot. A wafer is removed from training if its map also exists in validation or test, and from validation if it exists in the test part.

**Some wafers were probably recorded twice.** A review before the test found nearly identical maps with the same wafer number in neighbouring lots. The dataset does not explain them, and the split cannot separate them. 563 of the 5,106 test wafers with a pattern have such a near-copy in training or validation, among them 46% of the class Center. They were [listed before the test](docs/protocol_addition.md), and macro F1 and both comparisons are also given without them.

**"none" does not mean free of defects.** On a typical wafer of this class, about 10% of the dies fail as well, but in no named pattern.

**Only training is balanced.** 85% of the test wafers are "none", as in the labeled data. In training, "none" is limited to 30,000 wafers, and rare classes weigh more in the loss. This limit leaves out 56,933 labeled wafers, and identical maps another 1,879.

**The images are 64x64.** Maps have 632 different sizes. Each one is padded to a square and resized with nearest neighbor, so no die becomes a mixture. Three channels say for every pixel: outside the wafer, normal die, or defective die. 3,481 labeled wafers have more than 64 dies on one side and lose some of them. In Scratch and Edge-Ring, these large wafers lose about half of their defective dies. Over all wafers, that is 14% of the defective dies of these two classes, and 1 to 5% in the others.

## Is the Vision Transformer right?

The original code of this repository normalized twice before each MLP and had no LayerNorm at the end of the encoder. Both are corrected. With the same weights, the model is compared with torchvision's `VisionTransformer`:

<!-- parity -->
| Largest difference from torchvision | patch size 8, float64 | patch size 4, float64 | patch size 8, float32 | patch size 4, float32 |
| --- | --- | --- | --- | --- |
| Embedding | 0.0e+00 | 0.0e+00 | 0.0e+00 | 0.0e+00 |
| Any encoder block | 1.4e-13 | 1.7e-13 | 7.8e-05 | 9.3e-05 |
| [CLS] after the last LayerNorm | 9.9e-15 | 9.3e-15 | 4.2e-06 | 5.0e-06 |
| Logits | 2.0e-14 | 1.0e-14 | 6.9e-06 | 8.1e-06 |
| Gradients | 7.5e-15 | 8.9e-15 | 6.4e-06 | 2.4e-06 |
<!-- end -->

- **In float64, both calculate the same** up to rounding, for outputs and gradients.
- **In float32, one limit was missed.** Before the comparison, the limit was set to 1e-5. The final outputs and the gradients meet it, but the outputs of the encoder blocks do not: they differ by up to 9.3e-5. These values are as large as 61, where float32 has only about seven digits, and in float64 the difference disappears. So it is rounding and not another calculation. The limit was not raised afterwards.
- **The Apple GPU agrees with the CPU** within 7.8e-6 for the logits. This was measured on a real Mac; CI skips it, because PyTorch itself calculates wrongly on the virtual GPU there. The code also accepts CUDA, but this was never tested.

[Tests](tests/test_vit.py) put the old defects back and show that this comparison notices them. The [audit](docs/audit.md) lists everything that was found in the original code.

## Results in detail

![F1 by class. The three models are close for Center, Edge-Ring, Near-full and Random. The CNN leads for Donut, Edge-Loc and Loc, and by far for Scratch, with 0.74 against about 0.2.](docs/results/classes.png)

All numbers here are means of the three seeds.

- **The CNN has the higher F1 in eight of nine classes.** The exception is Random, with 0.898 against 0.905 for both Vision Transformers.
- **Scratch is where the Vision Transformers fail.** ViT-8 calls 42% of the scratches "none", and only 15% of its Scratch answers are right. For the CNN it is 65%.
- **Loc and Edge-Loc are hard for every model.** Even the CNN reaches only 0.717 and 0.790.
- **Missed patterns and false alarms:** of the 5,106 test wafers with a pattern, the CNN calls 204 "none", and ViT-8 372. Of the 29,486 others, the CNN reports a pattern for 638, and ViT-8 for 1,178.
- **Without the near-copies,** all scores are 0.015 to 0.018 lower, and the CNN leads by practically the same distance ([table](docs/results/README.md#without-the-near-copies)).

**ViT-8 already learns less on the training wafers.** In the last epoch, its loss is about as high on the training wafers (0.27 to 0.30) as in validation (0.28 to 0.29). The CNN reaches 0.16 to 0.17 on both. So the gap is already there on wafers that the models were trained on. The two parts have different shares of "none", so this does not rule out overfitting on rare classes.

**Possible reasons, not tested:** a convolution compares neighbouring dies from the first layer on, and uses the same weights everywhere on the wafer. The Vision Transformer has to learn neighbourhood and position from the training wafers. A patch of 8x8 pixels also turns a thin scratch into a few numbers at once, but smaller patches did not solve this. Longer training, other settings or a larger model might.

| CNN, the published model | ViT-8, the published model |
|---|---|
| ![Confusion matrix of the CNN. More than half of the mistakes are between Edge-Loc, Loc and none.](docs/results/confusion-cnn.png) | ![Confusion matrix of ViT-8. Of 239 scratches, 74 are recognized and 112 are called none.](docs/results/confusion-vit-8.png) |

Precision, recall, learning curves, all confusion matrices and all runs: [docs/results](docs/results/README.md).

## Patch size 8 or 4

<!-- patch -->
|  | Patch size 8 | Patch size 4 |
| --- | --- | --- |
| Patches | 64 | 256 |
| Multiplications per wafer (calculated) | 33 million | 166 million |
| Share of attention between tokens (calculated) | 10% | 31% |
| Parameters | 473,289 | 477,897 |
| CPU time, 1 wafer (measured) | 0.8 ms | 1.8 ms |
| CPU time, 32 wafers (measured) | 6 ms | 38 ms |
| Test macro F1, mean of three seeds (lowest to highest) | 0.773 (0.770 to 0.777) | 0.762 (0.753 to 0.779) |
| Recall Edge-Loc, mean of three seeds | 0.793 | 0.793 |
| Recall Loc, mean of three seeds | 0.648 | 0.648 |
| Recall Scratch, mean of three seeds | 0.375 | 0.283 |
<!-- end -->

**Overall, smaller patches did not help.** They show finer details, which might help with thin scratches. But ViT-4 finds 28% of the scratches and ViT-8 38%, a difference of 9 points (3 to 16), and the seeds overlap. For Edge-Loc and Loc the recall is the same, with more wrong answers. For Center it is 3.5 points higher (2.3 to 5.0). By the rules, a single class is a hint and not a result.

**Training chance is as large as the difference.** One of the three ViT-4 models, the published one, scored higher than every ViT-8 model. By the rules, ViT-8 is better on all test wafers, but without the near-copies there is no clear difference. What can be said: smaller patches brought no gain here, and they cost time.

ViT-4 used the learning rate that was best for ViT-8, and equally many epochs. With its own tuning it might do better.

## Latency on a laptop CPU

<!-- latency -->
| Model | Weights file | Multiplications per wafer (calculated) | 1 wafer, ms: median (middle half), 95th percentile | 32 wafers, ms |
| --- | --- | --- | --- | --- |
| CNN | 1.57 MB | 60 million | 0.66 (0.65 to 0.66), 0.68 | 15.93 (15.84 to 16.04), 16.38 |
| ViT-8 | 1.90 MB | 33 million | 0.78 (0.77 to 0.79), 0.82 | 5.75 (5.73 to 5.76), 5.81 |
| ViT-4 | 1.92 MB | 166 million | 1.83 (1.82 to 1.85), 1.88 | 37.98 (37.92 to 38.06), 38.46 |
<!-- end -->

<!-- ratios -->
| Time ratio, median of 6 rounds (lowest to highest) | 1 wafer | 32 wafers |
| --- | --- | --- |
| ViT-8 / CNN | 1.19 (1.17 to 1.19), CNN is faster | 0.36 (0.36 to 0.36), CNN is slower |
| ViT-4 / ViT-8 | 2.35 (2.32 to 2.38), ViT-8 is faster | 6.61 (6.58 to 6.63), ViT-8 is faster |
| ViT-4 / CNN | 2.78 (2.76 to 2.80), CNN is faster | 2.38 (2.37 to 2.40), CNN is faster |
<!-- end -->

- **One wafer:** the CNN is the fastest. ViT-8 needs 1.19 times and ViT-4 2.78 times as long.
- **32 wafers at once:** the order changes. ViT-8 needs only 0.36 times as long as the CNN, and ViT-4 2.38 times.
- **Counting multiplications does not predict the time.** ViT-4 needs 5.0 times as many as ViT-8, but 2.35 times as long for one wafer and 6.61 times for 32.

Measured on an Apple M2 with 8 GB of memory and no fan, with PyTorch 2.16.0 on the CPU and 4 threads. The time runs from the 64x64 maps in memory to the class numbers. Reading and resizing the original maps is not included. Every value comes from 120 samples in six rounds, each round with another order of the models. At every check, the Mac was on mains power and cool, and no measurement had to be repeated.

## Try it

Python 3.11 or later, on Linux or on a Mac with Apple Silicon. The model needs only PyTorch, NumPy and safetensors, and the trained weights are in this repository.

```bash
git clone https://github.com/eunsolch/vision-transformer-pytorch.git
cd vision-transformer-pytorch
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

A wafer map is an array with 0 outside the wafer, 1 for a normal die and 2 for a defective one. **This one is made up** and only shows how to call the models:

```python
import numpy as np
import torch
from wafer_vit import models
from wafer_vit.labels import CLASSES
from wafer_vit.preprocess import to_channels, to_square_image

y, x = np.mgrid[-1:1:39j, -1:1:39j]
distance = np.hypot(x, y)
defective = (distance < 0.3) | (np.random.default_rng(0).random(x.shape) < 0.05)
wafer = np.where(distance > 1, 0, np.where(defective, 2, 1)).astype(np.uint8)

image = torch.from_numpy(to_square_image(wafer, 64))[None]
for name in ("cnn", "vit-8", "vit-4"):
    model = models.load(f"weights/{name}.safetensors")
    with torch.inference_mode():
        print(name, CLASSES[model(to_channels(image)).argmax()])
# cnn Center
# vit-8 Center
# vit-4 Center
```

The Vision Transformer can be used without wafers as well. Settings that do not fit together are refused:

```python
import torch
from wafer_vit.vit import ViT, ViTConfig

model = ViT(ViTConfig(image_size=32, patch_size=4, num_classes=10))
print(tuple(model(torch.zeros(2, 3, 32, 32)).shape))
# (2, 10)
```

## Reproduce

```bash
pip install -c constraints.txt -e ".[data,report,reference,test]"    # the versions used here, Python 3.12 or later
pytest                                      # no download, no GPU
python tools/audit_original.py              # what was wrong in the original code
python tools/verify_model.py --out artifacts/parity.json    # comparison with torchvision, on a Mac also with its GPU

python -m wafer_vit.wm811k                  # downloads 345 MB; with the next step, 5 GB on the disk
python -m wafer_vit.prepare                 # images, split and leakage checks
```

To train and measure everything on your own Mac:

```bash
OUT=artifacts/my-mac                        # ignored by Git, the published results stay untouched
python -m wafer_vit.train search            # about 75 minutes on an Apple M2
for model in cnn vit-8 vit-4; do python -m wafer_vit.train final --model $model; done    # several hours, most of them for ViT-4
python -m wafer_vit.near_copies --out $OUT
python -m wafer_vit.evaluate --out $OUT     # opens the test part
python -m benchmarks.report --results $OUT --collect
python -m benchmarks.latency --out $OUT --weights $OUT/weights    # mains power, other programs closed
python -m benchmarks.report --results $OUT
```

An interrupted step continues with the same command. The data goes to `~/.cache/wafer-vit`, or to the folder in the variable `WAFER_DATA`. Training on the Apple GPU is not exactly repeatable, so own results will differ slightly.

The rules for training, comparison and measurement were [written down](docs/protocol.md) and pushed before the first training. All results: [docs/results](docs/results).

## Structure

```
src/wafer_vit/   Vision Transformer, CNN, dataset, split, training, evaluation
benchmarks/      CPU latency, and the report made from all raw results
tests/           run without the dataset, on small made-up wafer maps
weights/         one trained model of each kind, chosen by validation
docs/            audit, history, rules, results
tools/           runs the original code, records the comparison with torchvision
```

[CI](.github/workflows/ci.yml) runs the tests on Linux and on Apple Silicon. One more job follows the [installation](#try-it) with the newest version of every package and runs both examples. CI never trains on real wafers and never checks speed.

## Limits

- **This is about small models with little tuning.** The Vision Transformers have under half a million parameters and were trained from scratch for 20 epochs. Three learning rates were tried for the CNN and for ViT-8. The best one for the CNN is at the edge of this range, so a better value may lie outside. A larger, pretrained or longer trained Vision Transformer could come out differently.
- **One dataset, one split, three seeds.** The 95% intervals cover the choice of the test lots. They cover neither the training data nor the random seed.
- **The scores depend on the group of lots.** The dataset's authors labeled two groups, which they call "Training" and "Test". The CNN reaches 0.93 on test wafers from the first and 0.75 on those from the second, ViT-8 0.85 and 0.63. So the main scores depend on the mix, but the CNN leads in both. This was calculated after the test and was not planned ([table](docs/results/README.md#two-groups-of-lots)).
- **New products and later lots were not tested.** Almost all test wafers have a map size that also occurs in training, and the lots of all parts are mixed over the whole range of lot numbers.
- **The labeled wafers are a selection.** Only one of them has no defective die, against 9% of the unlabeled ones. So the models could not learn clean wafers: of four clean made-up maps, every model gives at least one a pattern. Precision and false alarms hold for this selection, not for a production line.
- **The labels are taken as they are.** Every wafer has one label. Wrong labels were not searched for, although 14 maps occur more than once with different labels.
- **The latency is that of one laptop CPU.** GPUs and industrial hardware were not measured.
- **The dataset's server offers no HTTPS.** The checksum shows that a download equals the file used here. It cannot prove that this file was the original.

## Where this started

The first version was a small tutorial for CIFAR-10, derived from [a repository by Tin Nguyen](https://github.com/tintn/vision-transformer-from-scratch). Its training script could not run, and its test images were randomly changed. The old accuracy of 55.04% on CIFAR-10 is [kept as a historical, unverified number](docs/history.md#the-old-cifar-10-result) and cannot be compared with anything above. The page also names two authors who had not been credited. The new version was built with AI assistance.

## References

1. Ming-Ju Wu, Jyh-Shing Roger Jang, and Jui-Long Chen, "Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets," in *IEEE Transactions on Semiconductor Manufacturing*, vol. 28, no. 1, pp. 1-12, Feb. 2015, [doi: 10.1109/TSM.2014.2364237](https://doi.org/10.1109/TSM.2014.2364237).
2. MIR-WM811K: Dataset for wafer map failure pattern recognition, 2015, http://mirlab.org/dataset/public/. Copyright 2015 Jyh-Shing Roger Jang. Its [conditions](THIRD_PARTY.md#data) permit use and redistribution with these two citations. The dataset is not part of this repository.
3. Alexey Dosovitskiy et al., [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929), 2021.

## License

MIT. The model is derived from [vision-transformer-from-scratch](https://github.com/tintn/vision-transformer-from-scratch) by Tin Nguyen ([LICENSE.txt](LICENSE.txt)). Changes and new code: Eunsol Choi ([LICENSE-Modification.txt](LICENSE-Modification.txt)). All notices: [THIRD_PARTY.md](THIRD_PARTY.md).
