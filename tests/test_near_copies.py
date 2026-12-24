"""Wafers that were recorded again under a neighbouring lot number: found by number, lot and map, without any model."""
import csv

import numpy as np
import pytest

from tests.made_up import wafer
from wafer_vit import near_copies, prepare, split
from wafer_vit.labels import CLASSES, DEFECTIVE, NONE, NORMAL
from wafer_vit.preprocess import to_square_image


def write_project(folder, wafers):
    """``wafers``: (map, class, lot, wafer number, part). The authors' group is made up from the wafer number."""
    maps, labels, lots, numbers, parts = zip(*wafers)
    groups = ["" if n < 0 else "Test" if number > 1 else "Training" for n, number in zip(labels, numbers)]
    np.save(folder / "maps.npy", np.stack([to_square_image(m, 64) for m in maps]))
    np.savez(folder / "wafers.npz", label=np.array(labels, np.int8), lot=np.array(lots, "U10"), wafer=np.array(numbers, np.int16), part=np.array(parts, np.int8), original_part=np.array(groups),
             height=np.array([m.shape[0] for m in maps], np.int16), width=np.array([m.shape[1] for m in maps], np.int16))


def again(m, more=3, seed=1):
    """The same wafer, with a few more defective dies."""
    m, rng = m.copy(), np.random.default_rng(seed)
    y, x = np.nonzero(m == NORMAL)
    chosen = rng.choice(len(y), more, replace=False)
    m[y[chosen], x[chosen]] = DEFECTIVE
    return m


@pytest.fixture
def center():
    return wafer("Center", np.random.default_rng(0))


def test_the_same_wafer_under_a_neighbouring_lot_is_found(tmp_path, center):
    write_project(tmp_path, [(again(center), 0, "lot12", 7, split.TEST), (center, 0, "lot10", 7, split.TRAIN), (wafer("none", np.random.default_rng(1)), NONE, "lot12", 8, split.TEST)])
    twin, = near_copies.find(tmp_path)
    assert (twin.row, twin.lot, twin.wafer, twin.label, twin.other_row, twin.other_lot, twin.other_part) == (0, "lot12", 7, "Center", 1, "lot10", "train")
    assert 0.9 < twin.overlap < 1


def test_the_validation_part_counts_as_seen_as_well(tmp_path, center):
    write_project(tmp_path, [(again(center), 0, "lot12", 7, split.TEST), (center, 0, "lot13", 7, split.VALIDATION)])
    assert [t.other_part for t in near_copies.find(tmp_path)] == ["validation"]


@pytest.mark.parametrize("lot, number, part, change", [
    ("lot16", 7, split.TRAIN, None),  # four lots away
    ("lot11", 6, split.TRAIN, None),  # another wafer of a neighbouring lot
    ("lot11", 7, split.TEST, None),  # in the test part itself
    ("lot11", 7, split.DUPLICATE, None),  # removed, so no model has seen it
    ("lot11", 7, split.TRAIN, "Donut"),  # another pattern
])
def test_other_wafers_are_not_near_copies(tmp_path, center, lot, number, part, change):
    other = wafer(change, np.random.default_rng(4)) if change else center
    write_project(tmp_path, [(again(center), 0, "lot12", 7, split.TEST), (other, 0, lot, number, part)])
    assert near_copies.find(tmp_path) == []


def test_only_the_most_similar_twin_is_listed(tmp_path, center):
    write_project(tmp_path, [(again(center), 0, "lot12", 7, split.TEST), (again(center, 30), 0, "lot11", 7, split.TRAIN), (center, 0, "lot13", 7, split.TRAIN)])
    assert [t.other_row for t in near_copies.find(tmp_path)] == [2]


def test_wafers_without_a_defect_never_match(tmp_path):
    clean = np.where(wafer("none", np.random.default_rng(2)) == DEFECTIVE, NORMAL, wafer("none", np.random.default_rng(2)))
    write_project(tmp_path, [(clean, NONE, "lot1", 1, split.TEST), (clean, NONE, "lot2", 1, split.TRAIN)])
    assert near_copies.find(tmp_path) == []


def test_unlabeled_wafers_keep_rows_and_maps_together(tmp_path, center):
    """maps.npy holds labeled wafers only, but ``row`` counts all wafers of the original file."""
    write_project(tmp_path, [(center, 0, "lot10", 7, split.TRAIN), (again(center), 0, "lot12", 7, split.TEST)])
    with np.load(tmp_path / "wafers.npz") as f:
        w = {k: np.insert(f[k], 0, f[k][:1], axis=0) for k in f.files}
    w["label"][0], w["part"][0] = -1, split.UNUSED
    np.savez(tmp_path / "wafers.npz", **w)
    assert [(t.row, t.other_row) for t in near_copies.find(tmp_path)] == [(2, 1)]


def test_the_list_is_written_and_read_back(tmp_path, center):
    write_project(tmp_path, [(again(center), 0, "lot12", 7, split.TEST), (center, 0, "lot10", 7, split.TRAIN)])
    near_copies.write(tmp_path, tmp_path / "out")
    with (tmp_path / "out" / near_copies.FILE).open() as f:
        assert list(csv.DictReader(f))[0]["class"] in CLASSES
    assert near_copies.rows(tmp_path / "out").tolist() == [0]
    assert np.isin(near_copies.rows(tmp_path / "out"), prepare.load_part(tmp_path, "test").rows).all()


def test_the_published_list_of_lots_is_complete(tmp_path):
    """A lot whose labeled wafers were all removed as copies is in no part, but it is listed."""
    m = wafer("Loc", np.random.default_rng(3))
    write_project(tmp_path, [(m, 4, "lot1", 1, split.TRAIN), (m, 4, "lot2", 1, split.DUPLICATE), (m, 4, "lot10", 1, split.TEST), (m, 4, "lot10", 2, split.DUPLICATE),
                             (m, NONE, "lot3", 1, split.TRAIN_UNUSED), (m, -1, "lot4", 1, split.UNUSED)])
    (tmp_path / "dataset.json").write_text("{}")
    prepare.publish(tmp_path, tmp_path / "out")
    assert (tmp_path / "out/lots.csv").read_text().splitlines() == ["lot,part,authors_group", "lot1,train,Training", "lot2,removed,Training", "lot3,train,Training", "lot10,test,both"]
