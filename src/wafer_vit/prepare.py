"""Prepare the dataset once: images, labels, parts, and a report about all of it.

    python -m wafer_vit.prepare       # after python -m wafer_vit.wm811k

Writes next to the dataset: ``maps.npy`` with the images of all labeled wafers, ``wafers.npz`` with one row
per wafer of the original file, and ``dataset.json``.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np

from . import split as s
from . import wm811k
from .labels import CLASSES, DEFECTIVE, UNLABELED, label_number
from .models import IMAGE_SIZE
from .preprocess import key, lost_defects, symmetric_key, to_square_image

NONE_LIMIT = 30_000
PARTS = {"train": s.TRAIN, "validation": s.VALIDATION, "test": s.TEST}
CHUNK = 4000


class Part(NamedTuple):
    maps: np.ndarray  # (wafers, 64, 64), uint8
    labels: np.ndarray
    lots: np.ndarray
    rows: np.ndarray  # position in the original file, from 0


def _chunk(path: Path, start: int, stop: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    rows, images = [], []
    for r in wm811k.read(path, start, stop):
        label = label_number(r.label)
        raw = image_key = lost = 0
        if label != UNLABELED:
            image = to_square_image(r.map, IMAGE_SIZE)
            images.append(image)
            raw, image_key, lost = symmetric_key(r.map), symmetric_key(image), lost_defects(r.map, IMAGE_SIZE)
        rows.append((r.lot, int(r.wafer), label, r.original_part, *r.map.shape, int(np.count_nonzero(r.map)),
                     int((r.map == DEFECTIVE).sum()), lost, key(r.map), raw, image_key))
    names = ("lot", "wafer", "label", "original_part", "height", "width", "dies", "defective", "lost", "key", "symmetric_key", "image_key")
    types = ("U10", np.int16, np.int8, "U8", np.int16, np.int16, np.int32, np.int32, np.int32, np.uint64, np.uint64, np.uint64)
    columns = {n: np.array(values, dtype=t) for n, t, values in zip(names, types, zip(*rows))}
    if (longest := max(len(r[0]) for r in rows)) > 10:
        raise ValueError(f"a lot name has {longest} characters")
    return columns, np.array(images, np.uint8).reshape(-1, IMAGE_SIZE, IMAGE_SIZE)


def prepare(folder: Path, *, workers: int | None = None, none_limit: int = NONE_LIMIT) -> dict:
    path = folder / wm811k.MATLAB_FILE
    total = wm811k.count(path)
    starts = range(0, total, CHUNK)
    with ProcessPoolExecutor(workers or max(1, (os.cpu_count() or 2) - 2)) as pool:
        found = list(pool.map(_chunk, [path] * len(starts), starts, [min(i + CHUNK, total) for i in starts]))
    wafers = {name: np.concatenate([columns[name] for columns, _ in found]) for name in found[0][0]}
    labeled = np.flatnonzero(wafers["label"] != UNLABELED)
    maps = np.lib.format.open_memmap(folder / "maps.npy", mode="w+", dtype=np.uint8, shape=(len(labeled), IMAGE_SIZE, IMAGE_SIZE))
    position = 0
    for _, images in found:
        maps[position : position + len(images)] = images
        position += len(images)
    maps.flush()
    wafers["part"] = np.full(total, s.UNUSED, np.int8)
    wafers["part"][labeled] = s.make_split(
        wafers["label"][labeled], wafers["lot"][labeled], [wafers["symmetric_key"][labeled], wafers["image_key"][labeled]], none_limit=none_limit, rows=labeled)
    np.savez_compressed(folder / "wafers.npz", **wafers)
    report = describe(wafers)
    (folder / "dataset.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def load_part(folder: Path, name: str) -> Part:
    """One part. The images stay on disk until they are used."""
    with np.load(folder / "wafers.npz", allow_pickle=False) as f:
        label, part, lot = f["label"], f["part"], f["lot"]
    labeled = np.flatnonzero(label != UNLABELED)
    chosen = np.flatnonzero(part[labeled] == PARTS[name])
    maps = np.load(folder / "maps.npy", mmap_mode="r", allow_pickle=False)
    rows = labeled[chosen]
    return Part(maps[chosen], label[rows].astype(np.int64), lot[rows], rows)


def _per_class(labels: np.ndarray) -> dict[str, int]:
    return {name: int((labels == i).sum()) for i, name in enumerate(CLASSES)}


def describe(w: dict[str, np.ndarray]) -> dict:
    """Everything that is said about the dataset in the documentation."""
    labeled = w["label"] != UNLABELED
    label, side = w["label"][labeled], np.maximum(w["height"], w["width"])
    sizes = Counter(zip(w["height"].tolist(), w["width"].tolist()))
    lots, lot_sizes = np.unique(w["lot"], return_counts=True)
    repeats = {}
    for name, k in (("all wafers", w["key"]), ("labeled wafers", w["key"][labeled]), ("labeled, rotated or mirrored", w["symmetric_key"][labeled]),
                    ("labeled, as 64x64 image, rotated or mirrored", w["image_key"][labeled])):
        _, where, times = np.unique(k, return_inverse=True, return_counts=True)
        repeats[name] = {"wafers_with_a_twin": int((times[where] > 1).sum()), "different_maps": len(times)}
    _, where = np.unique(w["key"][labeled], return_inverse=True)
    lowest, highest = np.full(where.max() + 1, 99), np.full(where.max() + 1, -1)
    np.minimum.at(lowest, where, label)
    np.maximum.at(highest, where, label)
    loss = {}
    for i, name in enumerate(CLASSES):
        mine = labeled & (w["label"] == i)
        large = mine & (side > IMAGE_SIZE)
        loss[name] = {
            "wafers_larger_than_the_image": round(float(large.sum() / max(1, mine.sum())), 4),
            "defective_dies_lost": round(float(w["lost"][mine].sum() / max(1, w["defective"][mine].sum())), 4),
            "defective_dies_lost_by_larger_wafers": round(float(w["lost"][large].sum() / max(1, w["defective"][large].sum())), 4),
        }
    failing = w["defective"] / np.maximum(w["dies"], 1)
    typical = {name: round(float(np.median(failing[w["label"] == i])), 4) if (w["label"] == i).any() else None for i, name in enumerate(CLASSES)}
    train, test = w["part"] == s.TRAIN, w["part"] == s.TEST
    trained = set(zip(w["height"][train].tolist(), w["width"][train].tolist()))
    known = [size in trained for size in zip(w["height"][test].tolist(), w["width"][test].tolist())]
    parts = {}
    for name, code in PARTS.items():
        mine = w["part"] == code
        parts[name] = {"wafers": int(mine.sum()), "lots": len(np.unique(w["lot"][mine])), "classes": _per_class(w["label"][mine])}
    shared = {}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        # The limited normal wafers belong to the training side as well, so that no lot can hide there.
        first = np.isin(w["part"], (s.TRAIN, s.TRAIN_UNUSED)) if a == "train" else w["part"] == PARTS[a]
        second = w["part"] == PARTS[b]
        shared[f"{a} and {b}"] = {
            "lots": len(np.intersect1d(w["lot"][first], w["lot"][second])),
            "identical_maps": sum(len(np.intersect1d(w[k][first], w[k][second])) for k in ("symmetric_key", "image_key")),
        }
    return {
        "source": {"url": wm811k.URL, "bytes": wm811k.BYTES, "sha256": wm811k.SHA256},
        "wafers": len(labeled), "labeled": int(labeled.sum()), "unlabeled": int((~labeled).sum()), "classes": _per_class(label),
        "lots": {"all": len(lots), "with_a_labeled_wafer": len(np.unique(w["lot"][labeled])), "largest": int(lot_sizes.max()), "median_size": float(np.median(lot_sizes)),
                 "wafers_without_lot_name": int((w["lot"] == "").sum())},
        "map_sizes": {"different": len(sizes), "smallest_side": int(np.minimum(w["height"], w["width"]).min()), "largest_side": int(side.max()),
                      "most_common": [[f"{h}x{b}", n] for (h, b), n in sizes.most_common(5)],
                      "labeled_wafers_larger_than_the_image": int((side[labeled] > IMAGE_SIZE).sum())},
        "test_wafers_with_a_map_size_from_training": round(float(np.mean(known)), 4) if known else None, "median_share_of_defective_dies": typical,
        "wafers_without_a_defective_die": {"all": int((w["defective"] == 0).sum()), "labeled": int((labeled & (w["defective"] == 0)).sum())},
        "repeated_maps": repeats, "identical_labeled_maps_with_different_labels": int((lowest != highest).sum()),
        "original_split": {name: _per_class(w["label"][w["original_part"] == name]) for name in ("Training", "Test")},
        "lost_by_resizing": loss, "parts": parts,
        "removed": {"same_map_in_another_part": _per_class(w["label"][w["part"] == s.DUPLICATE]), "normal_wafers_above_the_limit": int((w["part"] == s.TRAIN_UNUSED).sum())},
        "shared_between_parts": shared, "parts_sha256": hashlib.sha256(w["part"].tobytes()).hexdigest(),
    }


def publish(folder: Path, out: Path) -> None:
    """What the repository contains about the data: the report, and the part of every labeled lot. No wafer maps."""
    out.mkdir(parents=True, exist_ok=True)
    (out / "dataset.json").write_text((folder / "dataset.json").read_text(encoding="utf-8"), encoding="utf-8")
    side = {s.DUPLICATE: "removed", s.TRAIN: "train", s.TRAIN_UNUSED: "train", s.VALIDATION: "validation", s.TEST: "test"}
    with np.load(folder / "wafers.npz", allow_pickle=False) as f:
        labeled = f["part"] != s.UNUSED
        lots, parts, original = f["lot"][labeled], f["part"][labeled], f["original_part"][labeled]
    groups: dict[str, set] = {}
    for lot, name in set(zip(lots.tolist(), original.tolist())):
        groups.setdefault(lot, set()).add(name)
    order = np.argsort(parts != s.DUPLICATE, kind="stable")  # removed wafers first, so that a lot is only called removed if no wafer is left
    lots = {lot: side[part] for lot, part in zip(lots[order].tolist(), parts[order].tolist())}
    with (out / "lots.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["lot", "part", "authors_group"])  # the dataset's authors call their groups "Training" and "Test"
        writer.writerows([lot, part, *(groups[lot] if len(groups[lot]) == 1 else ["both"])] for lot, part in sorted(lots.items(), key=lambda item: (len(item[0]), item[0])))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--publish", type=Path, metavar="FOLDER", help="only copy the report and the list of lots to this folder")
    args = parser.parse_args()
    if args.publish:
        publish(wm811k.data_folder(), args.publish)
        return
    report = prepare(wm811k.data_folder(), workers=args.workers)
    print(json.dumps({k: report[k] for k in ("labeled", "unlabeled", "parts", "removed", "shared_between_parts")}, indent=1))


if __name__ == "__main__":
    main()
