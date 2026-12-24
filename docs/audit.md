# Audit of the original code

This project began in July 2025 as a small Vision Transformer tutorial, commit [`2698684`](https://github.com/eunsolch/vision-transformer-pytorch/tree/26986846c6254dd2aa466141a533d44625d92894). Before anything was changed, its code was read completely and run where possible. The measured values come from [`tools/audit_original.py`](../tools/audit_original.py), which runs the original files from Git history on random weights:

```bash
python tools/audit_original.py
```

The reference is the paper by Dosovitskiy et al., [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929), equations 1 to 4.

## The model, `vit.py`

| Part | Verdict | Evidence |
|---|---|---|
| Patch embedding | **Right** | A convolution with stride equal to the patch size is the same as one linear map per patch |
| CLS token and positions | **Right in structure** | Both start at zero. The setting `initializer_range` was never read |
| Attention scale and shapes | **Right** | One head agrees with PyTorch's own attention to 2e-08 |
| Attention speed | **Weak** | A Python loop computes one head after the other |
| Residual connections, order of LayerNorm | **Right** | LayerNorm comes before attention and before the MLP |
| MLP input | **Wrong** | It is normalized twice: `layernorm2` in the block, and a second LayerNorm inside the MLP. The second one changes the output as soon as its weights are trained |
| End of the encoder | **Wrong** | The LayerNorm of equation 4 is missing. The README described it |
| GELU | **Right** | The exact form |
| Settings | **Not checked** | 50 dimensions with 4 heads fail only when an image is processed. Misspelled settings are ignored |
| Input size | **Not checked** | A model for 32x32 images accepts 16x64 and 33x35. In the second case it silently drops pixels |

The double LayerNorm was added in this repository. The missing final LayerNorm is also missing in the code it was derived from.

## Training and evaluation

| Part | Verdict | Evidence |
|---|---|---|
| `train.py` | **Cannot run** | It needs `utils.py` and `data.py`, which are not there, and a class name that does not exist. Its settings have other names than the model reads |
| Loss | **Wrong** | `model(images)[0]` takes the scores of the first image only. It was written for a model that returns a pair |
| Evaluation | **Wrong** | `logits, _ = model(images)` unpacks the images of the batch |
| Notebook: test data | **Wrong** | The test set uses the training transform, so test images were randomly flipped and cropped |
| Notebook: selection | **Weak** | The test set was evaluated after every epoch, and there is no validation set |
| Notebook: repeatability | **Weak** | No seed, no versions, no saved model |
| Requirements | **Cannot be installed** | `torch==1.13.1` and `torchvision==0.4.2` belong to different releases. `einops` is missing |

## Other files

- `Version/vit_2.py` and `Version/vit_3.py` cannot be built, because constructors receive arguments they do not accept.
- `Version/vit_3.py` divides attention scores by the square root of the full width. It has to be the width of one head.
- `Version/vit_4.py` works. It is almost completely the work of another author, who was not named. See [history.md](history.md).

## What was done about it

The model was corrected and not replaced: [`src/wafer_vit/vit.py`](../src/wafer_vit/vit.py) is the same file with its history. For both wrong parts of the model, and for the wrong scale of `vit_3.py`, a [test](../tests/test_vit.py) puts the defect back and shows that the comparison with torchvision notices it. Impossible settings, misspelled settings and images of another size are now refused, and tests check that. The training code was written anew.
