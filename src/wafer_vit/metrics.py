"""Metrics for classes of very different size, and a fair comparison of two models on the same wafers."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .labels import CLASSES, DEFECTS, NONE

N = len(CLASSES)


def confusion(labels: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    """Rows are true classes, columns are predicted ones."""
    return np.bincount(np.asarray(labels) * N + np.asarray(predictions), minlength=N * N).reshape(N, N)


def _share(part, whole):
    return np.divide(part, whole, out=np.zeros(np.broadcast(part, whole).shape), where=np.asarray(whole) > 0)


def _scores(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precision, recall and F1 per class, for one confusion matrix or many at once. Without a wafer they are 0."""
    hits = np.diagonal(matrix, axis1=-2, axis2=-1)
    precision, recall = _share(hits, matrix.sum(-2)), _share(hits, matrix.sum(-1))
    return precision, recall, _share(2 * precision * recall, precision + recall)


def macro_f1(matrix: np.ndarray) -> np.ndarray:
    """The mean F1 of all classes: a class with 30 wafers counts as much as one with 29,000."""
    return _scores(matrix)[2].mean(-1)


def evaluate(labels: np.ndarray, predictions: np.ndarray) -> dict:
    m = confusion(labels, predictions)
    precision, recall, f1 = _scores(m)
    wafers = m.sum(1)
    defective, normal = int(wafers.sum() - wafers[NONE]), int(wafers[NONE])
    missed, alarms = int(m[:, NONE].sum() - m[NONE, NONE]), int(m[NONE].sum() - m[NONE, NONE])
    return {
        "wafers": int(m.sum()), "accuracy": float(np.trace(m) / m.sum()), "macro_f1": float(f1.mean()),
        "weighted_f1": float((f1 * wafers).sum() / wafers.sum()), "balanced_accuracy": float(recall.mean()),
        "per_class": {c: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]), "wafers": int(wafers[i])} for i, c in enumerate(CLASSES)},
        "normal_or_defective": {
            "defective": defective, "missed": missed, "missed_share": float(_share(missed, defective)),
            "normal": normal, "false_alarms": alarms, "false_alarm_share": float(_share(alarms, normal)),
            "missed_by_class": {c: int(m[i, NONE]) for i, c in enumerate(DEFECTS)},
        },
        "confusion": m.tolist(),
    }


def compare(
    labels: np.ndarray, first: Sequence[np.ndarray], second: Sequence[np.ndarray], lots: np.ndarray, *, repeats: int = 2000, seed: int = 0,
) -> dict:
    """Macro F1 of ``second`` minus ``first``, each averaged over its training seeds, with a 95% interval.

    The interval comes from drawing whole lots with replacement, because wafers of one lot resemble each
    other. It covers the choice of the test lots. It does not cover the training data or the random seed: the
    trained models stay the same in every draw.
    """
    names, lot_of = np.unique(lots, return_inverse=True)

    def per_lot(predictions):
        found = np.zeros((len(names), N * N))
        np.add.at(found, (lot_of, np.asarray(labels) * N + np.asarray(predictions)), 1)
        return found

    draws = np.random.default_rng(seed).multinomial(len(names), np.full(len(names), 1 / len(names)), size=repeats)
    draws = np.vstack([np.ones(len(names), int), draws])  # the first row is the real test part
    f1, recall = [], []
    for group in (first, second):
        scores = [_scores((draws @ per_lot(p)).reshape(-1, N, N)) for p in group]
        f1.append(np.mean([s[2].mean(-1) for s in scores], axis=0))
        recall.append(np.mean([s[1] for s in scores], axis=0))

    def interval(difference):
        return [round(float(x), 6) for x in np.percentile(difference[1:], [2.5, 97.5], axis=0)]

    def recalls(i):
        a, b = recall[0][:, i], recall[1][:, i]
        return {"first": float(a[0]), "first_interval_95": interval(a), "second": float(b[0]), "second_interval_95": interval(b),
                "difference": float(b[0] - a[0]), "interval_95": interval(b - a)}

    change = f1[1] - f1[0]
    low, high = interval(change)
    return {
        "first": float(f1[0][0]), "second": float(f1[1][0]), "difference": float(change[0]), "interval_95": [low, high],
        "verdict": "second is better" if low > 0 else "second is worse" if high < 0 else "no clear difference",
        "recall": {c: recalls(i) for i, c in enumerate(CLASSES)},
        "lots": len(names), "repeats": repeats,
    }
