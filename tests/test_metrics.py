"""Metrics against scikit-learn, and the comparison of two models lot by lot."""
import numpy as np
import pytest

from wafer_vit import metrics
from wafer_vit.labels import CLASSES, NONE


def answers(count=3000, seed=0, right=0.8):
    rng = np.random.default_rng(seed)
    labels = rng.choice(9, count, p=[0.03, 0.01, 0.04, 0.06, 0.03, 0.005, 0.01, 0.015, 0.8])
    return labels, np.where(rng.random(count) < right, labels, rng.integers(0, 9, count))


def test_every_number_agrees_with_scikit_learn():
    sk = pytest.importorskip("sklearn.metrics", reason='needs the "reference" extra')
    labels, predictions = answers()
    found = metrics.evaluate(labels, predictions)
    precision, recall, f1, support = sk.precision_recall_fscore_support(labels, predictions, labels=range(9), average=None, zero_division=0)
    for i, name in enumerate(CLASSES):
        c = found["per_class"][name]
        assert (c["precision"], c["recall"], c["f1"], c["wafers"]) == pytest.approx((precision[i], recall[i], f1[i], support[i]))
    assert found["accuracy"] == pytest.approx(sk.accuracy_score(labels, predictions))
    assert found["macro_f1"] == pytest.approx(sk.f1_score(labels, predictions, average="macro"))
    assert found["weighted_f1"] == pytest.approx(sk.f1_score(labels, predictions, average="weighted"))
    assert found["balanced_accuracy"] == pytest.approx(sk.balanced_accuracy_score(labels, predictions))
    assert found["confusion"] == sk.confusion_matrix(labels, predictions, labels=range(9)).tolist()


def test_missed_defects_and_false_alarms_are_counted_by_hand():
    labels = np.array([0, 0, 3, NONE, NONE, NONE, 7])
    predictions = np.array([NONE, 1, 3, NONE, 2, 0, NONE])
    found = metrics.evaluate(labels, predictions)["normal_or_defective"]
    assert found == {"defective": 4, "missed": 2, "missed_share": 0.5, "normal": 3, "false_alarms": 2, "false_alarm_share": pytest.approx(2 / 3),
                     "missed_by_class": {"Center": 1, "Donut": 0, "Edge-Loc": 0, "Edge-Ring": 0, "Loc": 0, "Near-full": 0, "Random": 0, "Scratch": 1}}


def test_a_model_that_always_says_none_looks_good_only_in_accuracy():
    labels, _ = answers()
    found = metrics.evaluate(labels, np.full(len(labels), NONE))
    assert found["accuracy"] > 0.75 and found["macro_f1"] < 0.11 and found["balanced_accuracy"] == pytest.approx(1 / 9)
    assert found["normal_or_defective"]["missed_share"] == 1


def test_a_class_that_never_occurs_does_not_count_as_right():
    found = metrics.evaluate(np.array([0, 0, 1]), np.array([0, 0, 1]))
    assert found["macro_f1"] == pytest.approx(2 / 9) and found["per_class"]["Scratch"]["f1"] == 0


def test_macro_f1_from_a_confusion_matrix_works_for_many_at_once():
    matrices = np.stack([metrics.confusion(*answers(seed=i)) for i in range(4)])
    assert metrics.macro_f1(matrices) == pytest.approx([metrics.evaluate(*answers(seed=i))["macro_f1"] for i in range(4)])


def test_the_interval_contains_zero_for_equal_models_and_not_for_different_ones():
    labels, good = answers(right=0.95)
    lots = np.array([f"lot{i // 10}" for i in range(len(labels))])
    also_good, bad = answers(right=0.95, seed=0)[1].copy(), np.where(np.random.default_rng(5).random(len(labels)) < 0.3, NONE, good)
    same = metrics.compare(labels, [good], [also_good], lots, repeats=200)
    assert same["difference"] == 0 and same["interval_95"] == [0, 0] and same["verdict"] == "no clear difference"
    worse = metrics.compare(labels, [good, good], [bad, bad], lots, repeats=200)
    assert worse["difference"] < 0 and worse["interval_95"][1] < 0 and worse["verdict"] == "second is worse"
    assert metrics.compare(labels, [bad], [good], lots, repeats=200)["verdict"] == "second is better"
    assert metrics.compare(labels, [bad], [good], lots, repeats=200) == metrics.compare(labels, [bad], [good], lots, repeats=200)


def test_whole_lots_are_resampled():
    """All differences sit in one lot. Resampling single wafers would hide how uncertain that is."""
    labels = np.array([0] * 50 + [1] * 50 + [NONE] * 900)
    a = labels.copy()
    b = labels.copy()
    b[:50] = NONE
    together, apart = np.array(["one"] * 50 + [f"l{i // 10}" for i in range(950)]), np.array([f"w{i}" for i in range(1000)])
    wide, narrow = (metrics.compare(labels, [a], [b], lots, repeats=400)["interval_95"] for lots in (together, apart))
    assert wide[1] == 0 and narrow[1] < 0  # without that lot there is no difference at all


def test_the_recall_of_each_model_has_an_interval_too():
    labels, good = answers(right=0.95)
    lots, bad = np.array([f"lot{i // 10}" for i in range(len(labels))]), np.where(labels == 4, NONE, good)
    found = metrics.compare(labels, [good], [bad], lots, repeats=200)["recall"]["Loc"]
    assert found["first"] == pytest.approx(metrics.evaluate(labels, good)["per_class"]["Loc"]["recall"]) and found["second"] == 0
    assert found["first_interval_95"][0] < found["first"] < found["first_interval_95"][1] and found["second_interval_95"] == [0, 0]
    assert found["difference"] == pytest.approx(found["second"] - found["first"])
