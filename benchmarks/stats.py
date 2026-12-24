"""Statistics of the raw latency samples, and the calculated cost of a model. The two are never mixed."""
from __future__ import annotations

import statistics

import numpy as np
from torch import nn

from wafer_vit.vit import ViT


def cells(rows: list[dict]) -> dict:
    """{(model, batch): statistics over all rounds}. Rejected measurements are not used."""
    samples: dict = {}
    for r in rows:
        if r["accepted"]:
            samples.setdefault((r["model"], r["batch"]), []).extend(r["samples_ms"])
    return {k: dict(zip(("p25_ms", "median_ms", "p75_ms", "p95_ms"), map(float, np.percentile(v, [25, 50, 75, 95])))) | {"n": len(v)} for k, v in samples.items()}


def compare(rows: list[dict], slow: str, fast: str, rounds: int) -> dict:
    """{batch: how many times faster ``fast`` is than ``slow``}, judged round by round. All ``rounds`` must be there."""
    medians = {(r["batch"], r["model"], r["round"]): statistics.median(r["samples_ms"]) for r in rows if r["accepted"]}
    found = {}
    for batch in sorted({b for b, _, _ in medians}):
        for name in (slow, fast):
            if {r for b, m, r in medians if (b, m) == (batch, name)} != set(range(rounds)):
                raise ValueError(f"{name} was not measured in all {rounds} rounds with batch size {batch}")
        ratios = [medians[batch, slow, r] / medians[batch, fast, r] for r in range(rounds)]
        verdict = "faster" if min(ratios) > 1 else "slower" if max(ratios) < 1 else "no clear difference"
        found[batch] = {"ratio": statistics.median(ratios), "lowest": min(ratios), "highest": max(ratios), "verdict": verdict}
    return found


def multiplications(model: nn.Module, image_size: int = 64) -> dict[str, int]:
    """Multiplications of matrix products and convolutions for one wafer, calculated from the architecture."""
    if isinstance(model, ViT):
        c, tokens = model.config, model.config.num_patches + 1
        d, m = c.hidden_size, c.mlp_size
        return {
            "patches": c.num_patches * c.channels * c.patch_size**2 * d, "linear layers": c.depth * tokens * (4 * d * d + 2 * d * m),
            "attention between tokens": c.depth * 2 * tokens**2 * d, "classifier": d * c.num_classes,
        }
    total, size = 0, image_size
    for layer in model.features:
        if isinstance(layer, nn.Conv2d):
            total += size**2 * layer.in_channels * layer.out_channels * layer.kernel_size[0] ** 2
        elif isinstance(layer, nn.MaxPool2d):
            size //= 2
    return {"convolutions": total, "classifier": model.classifier.in_features * model.classifier.out_features}
