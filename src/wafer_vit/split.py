"""Training, validation and test parts, separated by manufacturing lot.

Wafers of one lot went through the machines together and look alike. If they were on both sides, the
test would measure how well a model remembers lots.
"""
from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np

from .labels import CLASSES, NONE

UNUSED, TRAIN, VALIDATION, TEST, DUPLICATE, TRAIN_UNUSED = -1, 0, 1, 2, 3, 4
SHARES = (0.6, 0.2, 0.2)
SEED = "wafer-vit"


def _hash(seed: str, item) -> str:
    return hashlib.sha256(f"{seed}:{item}".encode()).hexdigest()


def assign_lots(labels: np.ndarray, lots: np.ndarray, seed: str = SEED) -> np.ndarray:
    """Whole lots to the three parts, so that every class is shared as 60/20/20 as well as possible.

    Lots with the rarest class are placed first, each where most of its share is still missing. The order
    among equal lots comes from a hash. Nothing but the class counts is looked at.
    """
    names, lot_of = np.unique(lots, return_inverse=True)
    counts = np.zeros((len(names), len(CLASSES)), int)
    np.add.at(counts, (lot_of, labels), 1)
    total = counts.sum(0)
    rarest_first = [c for c in np.argsort(total, kind="stable") if total[c]]
    rank = [next(i for i, c in enumerate(rarest_first) if row[c]) for row in counts]
    order = sorted(range(len(names)), key=lambda i: (rank[i], -counts[i, rarest_first[rank[i]]], _hash(seed, names[i])))
    placed, part = np.zeros((3, len(CLASSES))), np.empty(len(names), np.int8)
    for i in order:
        c = rarest_first[rank[i]]
        missing = [1 - placed[p, c] / (SHARES[p] * total[c]) for p in range(3)]
        missing_overall = [1 - placed[p].sum() / (SHARES[p] * total.sum()) for p in range(3)]
        best = max(range(3), key=lambda p: (round(missing[p], 12), missing_overall[p]))
        placed[best] += counts[i]
        part[i] = best
    return part[lot_of]


def make_split(
    labels: np.ndarray, lots: np.ndarray, keys: Sequence[np.ndarray], *, none_limit: int, seed: str = SEED, rows: np.ndarray | None = None,
) -> np.ndarray:
    """The part of every labeled wafer.

    ``keys`` identify maps. A training wafer whose map also exists in validation or test is taken out, and so
    is a validation wafer whose map exists in test. The test part is never changed. ``none_limit`` limits the
    wafers without a pattern in training only.
    """
    if (labels < 0).any():
        raise ValueError("unlabeled wafers cannot be split: nobody knows whether they have a pattern")
    rows = np.arange(len(labels)) if rows is None else rows
    part = assign_lots(labels, lots, seed)
    for smaller, protected in ((TRAIN, (VALIDATION, TEST)), (VALIDATION, (TEST,))):
        for k in keys:
            part[(part == smaller) & np.isin(k, k[np.isin(part, protected)])] = DUPLICATE
    normal = np.flatnonzero((part == TRAIN) & (labels == NONE))
    ordered = sorted(normal, key=lambda i: _hash(seed, rows[i]))
    part[ordered[none_limit:]] = TRAIN_UNUSED
    return part
