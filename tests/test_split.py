"""No lot and no identical map may be on two sides, and the split must be the same every time."""
import numpy as np
import pytest

from tests.made_up import collection
from wafer_vit import split as s
from wafer_vit.labels import CLASSES, NONE, UNLABELED
from wafer_vit.preprocess import symmetric_key


@pytest.fixture(scope="module")
def data():
    maps, labels, lots = collection(lots=200, per_lot=8)
    return labels, lots, np.array([symmetric_key(m) for m in maps])


def made(data, **options):
    labels, lots, keys = data
    return s.make_split(labels, lots, [keys], **{"none_limit": 500, **options})


def test_no_lot_is_on_two_sides(data):
    part = made(data)
    lots = data[1]
    sides = [set(lots[np.isin(part, codes)]) for codes in ((s.TRAIN, s.TRAIN_UNUSED), (s.VALIDATION,), (s.TEST,))]
    assert all(sides) and not (sides[0] & sides[1] or sides[0] & sides[2] or sides[1] & sides[2])


def test_the_shares_are_right_for_every_class(data):
    part, labels = s.assign_lots(data[0], data[1]), data[0]
    for number in range(len(CLASSES)):
        share = [np.mean(part[labels == number] == p) for p in (s.TRAIN, s.VALIDATION, s.TEST)]
        assert share == pytest.approx([0.6, 0.2, 0.2], abs=0.06), CLASSES[number]


def test_the_split_does_not_depend_on_order_or_chance(data):
    labels, lots, keys = data
    part, order = made(data), np.random.default_rng(1).permutation(len(labels))
    assert np.array_equal(made(data), part)
    assert np.array_equal(s.make_split(labels[order], lots[order], [keys[order]], none_limit=500, rows=order), part[order])
    assert not np.array_equal(made(data, seed="another"), part)


def test_identical_maps_never_reach_training_or_validation(data):
    labels, lots, keys = data
    part = s.assign_lots(labels, lots)
    train, validation, test = (np.flatnonzero(part == p) for p in (s.TRAIN, s.VALIDATION, s.TEST))
    keys = keys.copy()
    keys[train[0]], keys[train[1]], keys[validation[0]] = keys[test[5]], keys[validation[7]], keys[test[6]]
    found = s.make_split(labels, lots, [keys], none_limit=10**6)
    assert (found[[train[0], train[1], validation[0]]] == s.DUPLICATE).all()
    assert (found == s.TEST).sum() == len(test)  # the test part is never changed
    for a, b in ((s.TRAIN, s.VALIDATION), (s.TRAIN, s.TEST), (s.VALIDATION, s.TEST)):
        assert not set(keys[found == a]) & set(keys[found == b])


def test_every_kind_of_key_counts(data):
    labels, lots, keys = data
    part = s.assign_lots(labels, lots)
    a, b = np.flatnonzero(part == s.TRAIN)[0], np.flatnonzero(part == s.TEST)[0]
    second = np.array([f"row {i}" for i in range(len(labels))])
    second[a] = second[b]
    assert s.make_split(labels, lots, [keys, second], none_limit=10**6)[a] == s.DUPLICATE


def test_only_normal_training_wafers_are_limited(data):
    full, small = made(data, none_limit=10**6), made(data, none_limit=100)
    labels = data[0]
    assert ((small == s.TRAIN) & (labels == NONE)).sum() == 100
    changed = full != small
    assert (labels[changed] == NONE).all() and (full[changed] == s.TRAIN).all() and (small[changed] == s.TRAIN_UNUSED).all()


def test_unlabeled_wafers_are_refused(data):
    labels = data[0].copy()
    labels[3] = UNLABELED
    with pytest.raises(ValueError, match="unlabeled"):
        s.make_split(labels, data[1], [data[2]], none_limit=100)
