"""Train the CNN and the Vision Transformers under the same conditions. docs/protocol.md has the rules.

    python -m wafer_vit.train search                  # three learning rates each for the CNN and ViT-8, about an hour
    python -m wafer_vit.train final --model cnn       # seeds 0, 1 and 2 with the chosen rate; also vit-8 and vit-4

An interrupted run continues with the same command. Only training and validation wafers are read here.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from . import machine, metrics, models
from .labels import CLASSES
from .prepare import Part, load_part
from .preprocess import random_symmetry, to_channels
from .wm811k import data_folder

LEARNING_RATES = (3e-4, 1e-3, 3e-3)
SEEDS = (0, 1, 2)


class Settings(NamedTuple):
    model: str
    learning_rate: float
    seed: int
    epochs: int = 20
    batch_size: int = 256
    weight_decay: float = 0.05
    warmup: float = 0.05  # share of all steps
    largest_gradient: float = 1.0
    device: str = "mps"

    @property
    def folder(self) -> str:
        return f"{self.model}-lr{self.learning_rate:g}-seed{self.seed}"


def class_weights(labels: np.ndarray) -> torch.Tensor:
    """One over the square root of the class size, scaled so that the average training wafer has weight 1."""
    counts = np.bincount(labels, minlength=len(CLASSES))
    weights = np.divide(1, np.sqrt(counts), out=np.zeros(len(CLASSES)), where=counts > 0)
    return torch.tensor(weights / (weights * counts).sum() * counts.sum(), dtype=torch.float32)


def learning_rate(step: int, steps: int, highest: float, warmup: float = 0.05) -> float:
    """A straight rise, then half a cosine down to zero."""
    rise = max(1, round(warmup * steps))
    if step < rise:
        return highest * (step + 1) / rise
    return highest * 0.5 * (1 + math.cos(math.pi * (step - rise) / max(1, steps - rise)))


def parameter_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Weight decay only for the matrices of linear layers and convolutions."""
    decayed = [p for p in model.parameters() if p.dim() in (2, 4)]
    spared = [p for p in model.parameters() if p.dim() not in (2, 4)]
    return [{"params": decayed, "weight_decay": weight_decay}, {"params": spared, "weight_decay": 0.0}]


def _release_memory(device: str) -> None:
    """Without this, PyTorch keeps more memory of the Apple GPU after every change of the batch size, until macOS ends the process."""
    if device == "mps":
        torch.mps.empty_cache()


@torch.no_grad()
def scores(model: nn.Module, maps: np.ndarray, device: str, batch_size: int = 1024) -> torch.Tensor:
    model.eval()
    _release_memory(device)
    found = torch.cat([model(to_channels(torch.from_numpy(np.array(maps[i : i + batch_size])).to(device))).cpu() for i in range(0, len(maps), batch_size)])
    _release_memory(device)
    return found


def validate(model: nn.Module, part: Part, weights: torch.Tensor, device: str) -> tuple[float, dict]:
    logits, labels = scores(model, part.maps, device), torch.from_numpy(part.labels)
    return nn.functional.cross_entropy(logits, labels, weights).item(), metrics.evaluate(part.labels, logits.argmax(1).numpy())


def run(settings: Settings, training: Part, validation: Part, folder: Path, after_epoch: Callable[[int], None] | None = None, commit: str | None = None) -> dict:
    """One training. Writes ``run.json`` and the weights of the best epoch, and continues an interrupted run.

    ``commit`` is the version of the code that this process loaded. Files can change while it trains, so it is read at the start.
    """
    s, facts = settings, json.loads(json.dumps(settings._asdict()))
    finished, checkpoint = folder / "run.json", folder / "last.pt"
    if finished.exists():
        result = json.loads(finished.read_text(encoding="utf-8"))
        if result["settings"] != facts:
            raise ValueError(f"{folder.name} contains a run with other settings")
        return result
    commit = commit or machine.commit()
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(s.seed)
    model = models.build(s.model).to(s.device)
    optimizer = torch.optim.AdamW(parameter_groups(model, s.weight_decay), lr=s.learning_rate)
    maps, labels = torch.from_numpy(np.array(training.maps)), torch.from_numpy(training.labels)
    weights = class_weights(training.labels)
    loss_function = nn.CrossEntropyLoss(weights.to(s.device))
    steps_per_epoch = math.ceil(len(maps) / s.batch_size)
    epochs: list[dict] = []
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True, map_location=s.device)
        if state["settings"] != facts:
            raise ValueError(f"{folder.name} contains a run with other settings")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        epochs = json.loads(state["epochs"])
        if state["commit"].split(", continued with ")[-1] != commit:
            commit = f"{state['commit']}, continued with {commit}"
        else:
            commit = state["commit"]
    best = max((e["validation"]["macro_f1"] for e in epochs), default=-1.0)
    for epoch in range(len(epochs) + 1, s.epochs + 1):
        started, total = time.perf_counter(), torch.zeros((), device=s.device)
        chance = torch.Generator().manual_seed(1000 * s.seed + epoch)  # the same wafers in the same order for every model
        order = torch.randperm(len(maps), generator=chance)
        model.train()
        for number, chosen in enumerate(order.split(s.batch_size)):
            rate = learning_rate((epoch - 1) * steps_per_epoch + number, s.epochs * steps_per_epoch, s.learning_rate, s.warmup)
            for group in optimizer.param_groups:
                group["lr"] = rate
            images = to_channels(random_symmetry(maps[chosen], chance).to(s.device))
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(images), labels[chosen].to(s.device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), s.largest_gradient)
            optimizer.step()
            total += loss.detach() * len(chosen)
        trained = total.item() / len(maps)
        if not math.isfinite(trained):
            raise FloatingPointError(f"{folder.name}: the loss of epoch {epoch} is {trained}")
        validation_loss, found = validate(model, validation, weights, s.device)
        found.pop("confusion")
        epochs.append({"epoch": epoch, "train_loss": trained, "validation_loss": validation_loss, "validation": found, "seconds": round(time.perf_counter() - started, 1)})
        if found["macro_f1"] > best:
            best = found["macro_f1"]
            models.save(model, s.model, folder / "best.safetensors", settings=facts, epoch=epoch, validation_macro_f1=best)
        torch.save({"settings": facts, "model": model.state_dict(), "optimizer": optimizer.state_dict(), "epochs": json.dumps(epochs), "commit": commit}, checkpoint.with_suffix(".tmp"))
        checkpoint.with_suffix(".tmp").replace(checkpoint)
        print(f"{folder.name} epoch {epoch:2}: loss {trained:.4f}, validation macro F1 {found['macro_f1']:.4f}, best {best:.4f}, {epochs[-1]['seconds']:.0f} s", flush=True)
        if after_epoch:
            after_epoch(epoch)
    result = {
        "settings": facts, "parameters": models.count_parameters(model), "commit": commit, "environment": machine.environment(),
        "class_weights": dict(zip(CLASSES, [round(w, 4) for w in weights.tolist()])), "training_wafers": len(maps), "validation_wafers": len(validation.labels),
        "best_epoch": max(epochs, key=lambda e: e["validation"]["macro_f1"])["epoch"], "best_macro_f1": best,
        "seconds": round(sum(e["seconds"] for e in epochs), 1), "epochs": epochs,
    }
    finished.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    checkpoint.unlink()
    return json.loads(finished.read_text(encoding="utf-8"))


def choose_learning_rate(runs: list[dict]) -> float:
    """The rate with the highest validation macro F1; the smaller one if they are equal."""
    return max(runs, key=lambda r: (r["best_macro_f1"], -r["settings"]["learning_rate"]))["settings"]["learning_rate"]


def chosen_learning_rates(runs: Path) -> dict[str, float]:
    """From the finished search. ViT-4 takes the rate of ViT-8, so that only the patch size differs."""
    found = {}
    for name in ("cnn", "vit-8"):
        folders = [runs / Settings(name, rate, SEEDS[0]).folder for rate in LEARNING_RATES]
        found[name] = choose_learning_rate([json.loads((f / "run.json").read_text(encoding="utf-8")) for f in folders])
    return {**found, "vit-4": found["vit-8"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("search", "final"))
    parser.add_argument("--model", choices=list(models.NAMES), help="for final")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    folder, commit = data_folder(), machine.commit()
    if args.what == "search":
        plan = [Settings(name, rate, SEEDS[0], device=args.device) for name in ("cnn", "vit-8") for rate in LEARNING_RATES]
    elif args.model:
        plan = [Settings(args.model, chosen_learning_rates(folder / "runs")[args.model], seed, device=args.device) for seed in SEEDS]
    else:
        parser.error("final needs --model")
    training, validation = load_part(folder, "train"), load_part(folder, "validation")
    for settings in plan:
        result = run(settings, training, validation, folder / "runs" / settings.folder, commit=commit)
        print(f"{settings.folder}: best validation macro F1 {result['best_macro_f1']:.4f} in epoch {result['best_epoch']}", flush=True)


if __name__ == "__main__":
    main()
