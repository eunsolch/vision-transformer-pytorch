"""The three trained models by name, and their files: weights as safetensors, never as pickle."""
from __future__ import annotations

import json
from pathlib import Path

from torch import nn

from .cnn import WaferCNN
from .labels import CLASSES
from .vit import ViT, ViTConfig

IMAGE_SIZE = 64
NAMES = {"cnn": "CNN", "vit-8": "ViT-8", "vit-4": "ViT-4"}  # the number is the patch size


def build(name: str) -> nn.Module:
    """A model with fresh weights. The two ViTs differ only in the patch size."""
    if name == "cnn":
        return WaferCNN(image_size=IMAGE_SIZE, num_classes=len(CLASSES))
    if name in NAMES:
        return ViT(ViTConfig(image_size=IMAGE_SIZE, patch_size=int(name.removeprefix("vit-")), num_classes=len(CLASSES)))
    raise ValueError(f"unknown model {name!r}, choose from {', '.join(NAMES)}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save(model: nn.Module, name: str, path: str | Path, **facts) -> None:
    from safetensors.torch import save_file

    metadata = {"model": name, "classes": json.dumps(CLASSES), **{k: json.dumps(v) for k, v in facts.items()}}
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, path, metadata=metadata)


def facts(path: str | Path) -> dict:
    """What ``save`` was told about these weights: settings, epoch, validation result."""
    from safetensors import safe_open

    with safe_open(path, framework="pt") as f:
        return {k: json.loads(v) for k, v in f.metadata().items() if k not in ("model", "classes")}


def load(path: str | Path) -> nn.Module:
    """The model stored in ``path``, ready for inference."""
    from safetensors import safe_open

    with safe_open(path, framework="pt") as f:
        metadata, state = f.metadata(), {k: f.get_tensor(k) for k in f.keys()}
    if json.loads(metadata["classes"]) != list(CLASSES):
        raise ValueError(f"{Path(path).name} was trained with other classes: {metadata['classes']}")
    model = build(metadata["model"])
    model.load_state_dict(state)
    return model.eval()
