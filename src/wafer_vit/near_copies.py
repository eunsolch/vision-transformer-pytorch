"""Test wafers that were recorded again under a neighbouring lot number, with a few dies changed.

    python -m wafer_vit.near_copies --out docs/results       # before the test part is opened

A split by lot names cannot separate them, and they are not identical, so the search for identical maps does
not find them either. docs/protocol_addition.md explains the rule. No model is used here.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .labels import CLASSES, DEFECTIVE, UNLABELED
from .prepare import PARTS
from .wm811k import data_folder

FILE = "near_copies.csv"
LOT_DISTANCE, OVERLAP = 3, 0.7


class NearCopy(NamedTuple):
    row: int  # position in the original file, as in test_predictions.csv
    lot: str
    wafer: int
    label: str
    other_row: int
    other_lot: str
    other_part: str
    overlap: float  # defective pixels that both have, as a share of those that at least one has


def find(folder: Path, part: str = "test", seen: tuple[str, ...] = ("train", "validation")) -> list[NearCopy]:
    """Wafers of ``part`` with a twin in the parts ``seen``: the same wafer number, a lot number at most three away,
    the same map size, and more than 70% of the defective pixels in common. Of several twins the most similar counts."""
    with np.load(folder / "wafers.npz", allow_pickle=False) as f:
        w = {name: f[name] for name in ("label", "part", "lot", "wafer", "height", "width")}
    labeled = np.flatnonzero(w["label"] != UNLABELED)
    maps = np.load(folder / "maps.npy", mmap_mode="r", allow_pickle=False)
    w = {name: values[labeled] for name, values in w.items()}
    number = [int(lot.removeprefix("lot")) for lot in w["lot"]]
    identity = list(zip(number, w["wafer"].tolist(), w["height"].tolist(), w["width"].tolist()))
    names = {PARTS[name]: name for name in seen}
    known = defaultdict(list)
    for i in np.flatnonzero(np.isin(w["part"], list(names))):
        known[identity[i]].append(i)
    found = []
    for i in np.flatnonzero(w["part"] == PARTS[part]):
        lot, *same = identity[i]
        others = [j for step in range(-LOT_DISTANCE, LOT_DISTANCE + 1) for j in known.get((lot + step, *same), [])]
        mine = maps[i] == DEFECTIVE
        overlaps = [_overlap(mine, maps[j] == DEFECTIVE) for j in others]
        if overlaps and max(overlaps) > OVERLAP:
            j = others[int(np.argmax(overlaps))]
            found.append(NearCopy(int(labeled[i]), str(w["lot"][i]), int(w["wafer"][i]), CLASSES[w["label"][i]], int(labeled[j]), str(w["lot"][j]),
                                  names[int(w["part"][j])], round(max(overlaps), 4)))
    return found


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    either = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / either if either else 0.0


def write(folder: Path, out: Path) -> list[NearCopy]:
    found = find(folder)
    out.mkdir(parents=True, exist_ok=True)
    with (out / FILE).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["class" if name == "label" else name for name in NearCopy._fields])
        writer.writerows(found)
    return found


def rows(out: Path) -> np.ndarray:
    """The rows of the original file on the published list."""
    with (out / FILE).open(encoding="utf-8") as f:
        return np.array([int(r["row"]) for r in csv.DictReader(f)], dtype=np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    found = write(data_folder(), args.out)
    print(f"{len(found)} test wafers have a near-copy in training or validation: {dict(Counter(f.label for f in found))}")


if __name__ == "__main__":
    main()
