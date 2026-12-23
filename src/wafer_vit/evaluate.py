"""Open the test part once, for all trained models together. docs/protocol.md has the rules.

    python -m wafer_vit.evaluate --out docs/results

It stops if a run is missing, and it refuses to run again when results exist.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from . import machine, metrics, models
from .labels import NONE
from .prepare import load_part
from .train import SEEDS, Settings, chosen_learning_rates, scores
from .wm811k import data_folder

COMPARISONS = (("cnn", "vit-8"), ("vit-8", "vit-4"))


def evaluate(folder: Path, runs: Path, out: Path, chosen: dict[str, float], *, seeds: Sequence[int] = SEEDS, device: str = "mps", repeats: int = 2000) -> dict:
    target = out / "test.json"
    if target.exists():
        raise FileExistsError(f"{target.name} exists: the test part is evaluated once")
    files = {(name, seed): runs / Settings(name, chosen[name], seed).folder for name in models.NAMES for seed in seeds}
    for path in files.values():
        if not (path / "run.json").exists():
            raise FileNotFoundError(f"{path.name} is not finished; the test part stays closed")
    test = load_part(folder, "test")
    predictions, results = {}, {"majority": {"metrics": metrics.evaluate(test.labels, np.full(len(test.labels), NONE))}}
    for (name, seed), path in files.items():
        record = json.loads((path / "run.json").read_text(encoding="utf-8"))
        found = scores(models.load(path / "best.safetensors").to(device), test.maps, device).argmax(1).numpy()
        predictions[name, seed] = found
        results[f"{name}, seed {seed}"] = {"validation_macro_f1": record["best_macro_f1"], "epoch": record["best_epoch"], "metrics": metrics.evaluate(test.labels, found)}
    comparisons = {
        f"{a} against {b}": metrics.compare(test.labels, [predictions[a, s] for s in seeds], [predictions[b, s] for s in seeds], test.lots, repeats=repeats)
        for a, b in COMPARISONS
    }
    result = {"commit": machine.commit(), "environment": machine.environment(), "device": device, "learning_rates": chosen, "seeds": list(seeds),
              "wafers": len(test.labels), "lots": len(np.unique(test.lots)), "models": results, "comparisons": comparisons}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["row", "label", *(f"{name}, seed {seed}" for name, seed in predictions)])
        writer.writerows(zip(test.rows.tolist(), test.labels.tolist(), *(p.tolist() for p in predictions.values())))
    target.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    runs = data_folder() / "runs"
    result = evaluate(data_folder(), runs, args.out, chosen_learning_rates(runs), device=args.device)
    for name, r in result["models"].items():
        print(f"{name:16} accuracy {r['metrics']['accuracy']:.4f}, macro F1 {r['metrics']['macro_f1']:.4f}")
    for name, c in result["comparisons"].items():
        print(f"{name}: {c['difference']:+.4f}, 95% interval {c['interval_95']}, {c['verdict']}")


if __name__ == "__main__":
    main()
