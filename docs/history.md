# Where the code came from, and the old result

## Origin of the original files

The numbers compare lines after removing comments, empty lines and indentation.

| File in commit [`2698684`](https://github.com/eunsolch/vision-transformer-pytorch/tree/26986846c6254dd2aa466141a533d44625d92894) | Source | Identical lines | Today |
|---|---|---|---|
| `vit.py` | [tintn/vision-transformer-from-scratch](https://github.com/tintn/vision-transformer-from-scratch), MIT, Tin Nguyen | 88 of 150 | Corrected, now `src/wafer_vit/vit.py` |
| `train.py` | the same | 109 of 109 | Removed. It could not run |
| `vit.ipynb`, saving and plotting | the same | 100 of 101 | Removed |
| `Version/vit_2.py`, `Version/vit_4.py` | [lucidrains/vit-pytorch](https://github.com/lucidrains/vit-pytorch), MIT, Phil Wang | 71 of 94, 96 of 99 | Removed |
| `Version/vit_3.py` | [FrancescoSaverioZuppichini/ViT](https://github.com/FrancescoSaverioZuppichini/ViT), no license found | 81 of 126 | Removed |
| `assets/figure1.png` to `figure4.png` | Figures and text of the [ViT paper](https://arxiv.org/abs/2010.11929) | | Removed, replaced by an own diagram |

The original README named the first source and its license. **It did not name the other two.** This page corrects that. The files remain in the Git history, and their notices are in [THIRD_PARTY.md](../THIRD_PARTY.md).

## What is new in this repository

Everything except the structure of the model: the corrections in `vit.py`, the comparison with torchvision, the CNN, the complete wafer pipeline, training, evaluation, benchmarks, tests and documentation. It was built with AI assistance.

## The old CIFAR-10 result

| Figure | Value | What it is |
|---|---|---|
| Accuracy | 55.04% | CIFAR-10 test images after 10 epochs, from the output stored in the notebook |

**This number is historical and was not verified.** The test images were randomly flipped and cropped, the run had no seed, and the weights were not saved. The README gave a batch size of 4, the notebook used 32. The model also had the defects listed in [audit.md](audit.md). It is not compared with any result of this project, and it was not repeated.
