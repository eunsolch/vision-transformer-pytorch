"""Open the test part once, for all trained models together. docs/protocol.md has the rules.

    python -m wafer_vit.evaluate --out docs/results       # after python -m wafer_vit.near_copies --out docs/results

It stops before the test part is opened if a run or its weights are missing, and it refuses to run again when
results exist. The predictions of each model are kept in the data folder, so after a crash the same command
continues, runs no model twice, and names every start in the result.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from . import machine, metrics, models, near_copies
from .labels import NONE
from .prepare import load_part
from .train import SEEDS, Settings, chosen_learning_rates, scores
from .wm811k import data_folder

COMPARISONS = (("cnn", "vit-8"), ("vit-8", "vit-4"))
OPENED = "test_opened"  # folder next to the runs: when the test part was opened, and what each model answered


def _checked(path: Path, settings: Settings) -> dict:
    """The record of a finished run, if its weights are there and belong to it."""
    if not (path / "run.json").exists():
        raise FileNotFoundError(f"{path.name} is not finished; the test part stays closed")
    record = json.loads((path / "run.json").read_text(encoding="utf-8"))
    models.load(path / "best.safetensors")
    facts = models.facts(path / "best.safetensors")
    expected = {"settings": record["settings"], "epoch": record["best_epoch"], "validation_macro_f1": record["best_macro_f1"]}
    if facts != expected or any(record["settings"][k] != getattr(settings, k) for k in ("model", "learning_rate", "seed")):
        raise ValueError(f"the weights in {path.name} do not belong to its run.json; the test part stays closed")
    return record


def _predictions(path: Path, kept: Path, maps: np.ndarray, device: str) -> np.ndarray:
    """The answers of one model: calculated once, then read from the file ``kept``."""
    weights = hashlib.sha256((path / "best.safetensors").read_bytes()).hexdigest()
    if not kept.exists():
        found = scores(models.load(path / "best.safetensors").to(device), maps, device).argmax(1).numpy()
        part = kept.with_suffix(".part.npz")
        np.savez(part, predictions=found.astype(np.int8), weights=np.array(weights))
        part.replace(kept)
    with np.load(kept, allow_pickle=False) as f:
        if str(f["weights"]) != weights:
            raise ValueError(f"{path.name} has other weights than when the test part was opened")
        return f["predictions"].astype(np.int64)


def evaluate(folder: Path, out: Path, chosen: dict[str, float], *, seeds: Sequence[int] = SEEDS, device: str = "mps", repeats: int = 2000) -> dict:
    target, opened = out / "test.json", folder / OPENED
    if target.exists():
        raise FileExistsError(f"{target.name} exists: the test part is evaluated once")
    settings = {(name, seed): Settings(name, chosen[name], seed) for name in models.NAMES for seed in seeds}
    paths = {key: folder / "runs" / s.folder for key, s in settings.items()}
    records = {key: _checked(paths[key], s) for key, s in settings.items()}
    copies = near_copies.rows(out)

    opened.mkdir(exist_ok=True)
    with (opened / "starts.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "commit": machine.commit()}) + "\n")
    test = load_part(folder, "test")
    if not np.isin(copies, test.rows).all():
        raise ValueError(f"{near_copies.FILE} names wafers that are not in the test part")
    predictions = {key: _predictions(path, opened / f"{path.name}.npz", test.maps, device) for key, path in paths.items()}

    distinct = ~np.isin(test.rows, copies)

    def measured(found: np.ndarray) -> dict:
        return {"metrics": metrics.evaluate(test.labels, found), "without_near_copies": metrics.evaluate(test.labels[distinct], found[distinct])}

    def compared(chosen_wafers: np.ndarray) -> dict:
        return {
            f"{a} against {b}": metrics.compare(test.labels[chosen_wafers], *([predictions[name, s][chosen_wafers] for s in seeds] for name in (a, b)),
                                                test.lots[chosen_wafers], repeats=repeats)
            for a, b in COMPARISONS
        }

    results = {"majority": measured(np.full(len(test.labels), NONE))}
    for (name, seed), found in predictions.items():
        record = records[name, seed]
        results[f"{name}, seed {seed}"] = {"validation_macro_f1": record["best_macro_f1"], "epoch": record["best_epoch"], **measured(found)}
    result = {
        "commit": machine.commit(), "starts": [json.loads(line) for line in (opened / "starts.jsonl").read_text(encoding="utf-8").splitlines()],
        "environment": machine.environment(), "device": device, "learning_rates": chosen, "seeds": list(seeds),
        "wafers": len(test.labels), "lots": len(np.unique(test.lots)), "near_copies": len(copies), "models": results,
        "comparisons": compared(np.ones(len(test.labels), bool)), "comparisons_without_near_copies": compared(distinct),
    }
    with (out / "test_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["row", "lot", "label", *(f"{name}, seed {seed}" for name, seed in predictions)])
        writer.writerows(zip(test.rows.tolist(), test.lots.tolist(), test.labels.tolist(), *(p.tolist() for p in predictions.values())))
    target.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    folder = data_folder()
    result = evaluate(folder, args.out, chosen_learning_rates(folder / "runs"), device=args.device)
    for name, r in result["models"].items():
        print(f"{name:16} accuracy {r['metrics']['accuracy']:.4f}, macro F1 {r['metrics']['macro_f1']:.4f}")
    for name, c in result["comparisons"].items():
        print(f"{name}: {c['difference']:+.4f}, 95% interval {c['interval_95']}, {c['verdict']}")


if __name__ == "__main__":
    main()
