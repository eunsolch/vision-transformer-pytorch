# Third-party notices

## Code

**vision-transformer-from-scratch**, https://github.com/tintn/vision-transformer-from-scratch
`src/wafer_vit/vit.py` is derived from it. MIT License, Copyright (c) 2023 Tin Nguyen. Full text: [LICENSE.txt](LICENSE.txt).

**vit-pytorch**, https://github.com/lucidrains/vit-pytorch
`Version/vit_2.py` and `Version/vit_4.py` in the Git history of this repository are derived from it. The current files contain none of it.

> MIT License
>
> Copyright (c) 2020 Phil Wang
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

**FrancescoSaverioZuppichini/ViT**, https://github.com/FrancescoSaverioZuppichini/ViT
`Version/vit_3.py` in the Git history of this repository is derived from it. No license was found there, so the MIT License of this repository does not cover that file. The current files contain none of it.

**An Image is Worth 16x16 Words**, https://arxiv.org/abs/2010.11929, Alexey Dosovitskiy et al.
`assets/figure1.png` to `figure4.png` in the Git history of this repository show figures and text of this paper. The MIT License of this repository does not cover them. The current files contain none of them.

## Data

**MIR-WM811K**, http://mirlab.org/dataSet/public/MIR-WM811K.zip
The dataset itself is not in this repository. `lots.csv`, `near_copies.csv` and `test_predictions.csv` in `docs/results` contain lot names, wafer numbers, labels and the authors' groups from it, and `docs/results/examples.png` shows nine of its wafer maps. The models in `weights/` were trained with it. Its notice, from the readme inside the zip:

> Copyright 2015 Jyh-Shing Roger Jang (roger.jang@gmail.com)
>
> Redistribution and use of this data set, with or without modification, are permitted provided that the following conditions are met:
>
> 1. Redistribution in any form must retain the above copyright notice and this list of conditions.
> 2. Redistribution and use in any form must be accompanied by the following two citations:
>
>    [1] Ming-Ju Wu, Jyh-Shing Roger Jang, and Jui-Long Chen, "Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets," in IEEE Transactions on Semiconductor Manufacturing, vol. 28, no. 1, pp. 1-12, Feb. 2015, doi: 10.1109/TSM.2014.2364237.
>
>    [2] MIR-WM811K: Dataset for wafer map failure pattern recognition, 2015 http://mirlab.org/dataset/public/
