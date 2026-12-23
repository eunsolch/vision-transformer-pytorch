"""Record how closely the model agrees with torchvision, with the sizes used in this project.

    python tools/verify_model.py --out docs/results/parity.json

Needs the "reference" extra. The limits are in tests/tolerances.py and were fixed before the first comparison.
"""
from __future__ import annotations

import argparse
import copy
import json
import platform
import sys
from pathlib import Path

import torch
import torchvision

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from tests import tolerances  # noqa: E402
from tests.test_vit import filled, images, reference, stages, torchvision_name  # noqa: E402
from wafer_vit.vit import ViT, ViTConfig  # noqa: E402


def compare(config: ViTConfig, dtype: torch.dtype) -> dict[str, float]:
    model, x = filled(ViT(config)).to(dtype), images(8, config, dtype)
    theirs = reference(model)
    with torch.no_grad():
        ours, other = stages(model, x), stages(theirs, x)
    found = {name: (ours[name] - other[name]).abs().max().item() for name in ours}
    found["largest value in any block"] = max(ours[name].abs().max().item() for name in ours if name.startswith("block"))
    for m in (model, theirs):
        torch.nn.functional.cross_entropy(m(x), torch.arange(8)).backward()
    grads = dict(theirs.named_parameters())
    found["gradients"] = max((p.grad - grads[torchvision_name(n)].grad).abs().max().item() for n, p in model.named_parameters())
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = {
        "versions": {"torch": torch.__version__, "torchvision": torchvision.__version__}, "machine": f"{platform.system()} {platform.machine()}",
        "limits": {"float64": tolerances.FLOAT64, "gradients_float64": tolerances.GRADIENT_FLOAT64, "float32": tolerances.FLOAT32, "mps": tolerances.MPS_FLOAT32},
        "largest_absolute_difference": {},
    }
    for patch in (8, 4):
        config = ViTConfig(patch_size=patch)
        for dtype in (torch.float64, torch.float32):
            result["largest_absolute_difference"][f"patch size {patch}, {str(dtype).removeprefix('torch.')}"] = compare(config, dtype)
        if torch.backends.mps.is_available():
            model, x = filled(ViT(config)), images(8, config)
            with torch.no_grad():
                difference = (copy.deepcopy(model).to("mps")(x.to("mps")).cpu() - model(x)).abs().max().item()
            result["largest_absolute_difference"][f"patch size {patch}, Apple GPU against CPU"] = {"logits": difference}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["largest_absolute_difference"], indent=1))


if __name__ == "__main__":
    main()
