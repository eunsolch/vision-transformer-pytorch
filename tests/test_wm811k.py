"""Reading the original file without its pickle, and the complete preparation, on made-up data."""
import hashlib
import json
import zipfile

import numpy as np
import pytest

h5py = pytest.importorskip("h5py", reason='needs the "data" extra')

from tests.made_up import collection, write_matlab_file  # noqa: E402
from wafer_vit import prepare, wm811k  # noqa: E402
from wafer_vit import split as s  # noqa: E402
from wafer_vit.labels import CLASSES, UNLABELED  # noqa: E402


@pytest.fixture(scope="module")
def records():
    maps, labels, lots = collection(lots=40, per_lot=6)
    found = [
        {"dieSize": float((m > 0).sum()), "failureType": CLASSES[n], "lotName": lot, "trainTestLabel": "Training" if i % 2 else "Test",
         "waferIndex": float(i % 6 + 1), "waferMap": m}
        for i, (m, n, lot) in enumerate(zip(maps, labels, lots))
    ]
    for i in (3, 50, 51):
        found[i] = {**found[i], "failureType": "", "trainTestLabel": ""}
    return found


@pytest.fixture(scope="module")
def folder(records, tmp_path_factory):
    path = tmp_path_factory.mktemp("data")
    write_matlab_file(path / wm811k.MATLAB_FILE, records)
    prepare.prepare(path, workers=2, none_limit=60)
    return path


def test_every_field_is_read_as_it_was_written(folder, records):
    found = wm811k.read(folder / wm811k.MATLAB_FILE, 0, len(records))
    assert [r.lot for r in found] == [r["lotName"] for r in records]
    assert [r.wafer for r in found] == [r["waferIndex"] for r in records]
    assert [r.label for r in found] == [r["failureType"] for r in records]
    assert all(np.array_equal(r.map, w["waferMap"]) for r, w in zip(found, records))  # not transposed


def test_unlabeled_wafers_are_counted_and_not_used(folder, records):
    wafers = np.load(folder / "wafers.npz", allow_pickle=False)
    assert (wafers["label"] == UNLABELED).sum() == 3 and (wafers["part"][wafers["label"] == UNLABELED] == s.UNUSED).all()
    assert len(np.load(folder / "maps.npy", mmap_mode="r", allow_pickle=False)) == len(records) - 3
    report = json.loads((folder / "dataset.json").read_text())
    assert report["wafers"] == len(records) and report["unlabeled"] == 3 and sum(report["classes"].values()) == len(records) - 3


def test_maps_labels_and_parts_belong_together(folder, records):
    from wafer_vit.preprocess import to_square_image

    for part, name in ((s.TRAIN, "train"), (s.VALIDATION, "validation"), (s.TEST, "test")):
        data = prepare.load_part(folder, name)
        assert len(data.rows) > 0
        for i in (0, len(data.rows) - 1):
            record = records[data.rows[i]]
            assert CLASSES[data.labels[i]] == record["failureType"] and data.lots[i] == record["lotName"]
            assert np.array_equal(data.maps[i], to_square_image(record["waferMap"], 64))
        assert set(np.load(folder / "wafers.npz")["part"][data.rows]) == {part}


def test_wafers_without_a_defective_die_are_counted(folder):
    with np.load(folder / "wafers.npz") as f:
        w = {k: f[k].copy() for k in f.files}
    w["defective"][:] = 5
    w["defective"][[np.flatnonzero(w["label"] >= 0)[0], np.flatnonzero(w["label"] < 0)[0]]] = 0
    assert prepare.describe(w)["wafers_without_a_defective_die"] == {"all": 2, "labeled": 1}


def test_the_loss_of_large_wafers_has_its_own_number(folder):
    """Three wafers of one class: two small ones lose nothing, and the large one loses 30 of its 60 defective dies."""
    with np.load(folder / "wafers.npz") as f:
        w = {k: f[k].copy() for k in f.files}
    mine = np.flatnonzero(w["label"] == CLASSES.index("none"))
    w["label"][mine[3:]], w["part"][mine[3:]] = UNLABELED, s.UNUSED
    w["height"][mine[:3]], w["width"][mine[:3]], w["dies"][mine[:3]] = (30, 30, 70), (30, 30, 70), (100, 100, 100)
    w["defective"][mine[:3]], w["lost"][mine[:3]] = (10, 30, 60), (0, 0, 30)
    report = prepare.describe(w)
    assert report["lost_by_resizing"]["none"] == {"wafers_larger_than_the_image": 0.3333, "defective_dies_lost": 0.3, "defective_dies_lost_by_larger_wafers": 0.5}
    assert report["median_share_of_defective_dies"]["none"] == 0.3


def test_new_map_sizes_in_the_test_part_are_counted(folder):
    with np.load(folder / "wafers.npz") as f:
        w = {k: f[k].copy() for k in f.files}
    test = np.flatnonzero(w["part"] == s.TEST)
    assert prepare.describe(w)["test_wafers_with_a_map_size_from_training"] == 1
    w["height"][test[0]] = 77
    assert prepare.describe(w)["test_wafers_with_a_map_size_from_training"] == round(1 - 1 / len(test), 4)


def test_the_report_says_that_nothing_leaks(folder):
    leaks = json.loads((folder / "dataset.json").read_text())["shared_between_parts"]
    assert leaks == {pair: {"lots": 0, "identical_maps": 0} for pair in ("train and validation", "train and test", "validation and test")}


def test_a_changed_download_is_refused(tmp_path, monkeypatch):
    (tmp_path / wm811k.ZIP_FILE).write_bytes(b"something else")
    with pytest.raises(ValueError, match="not the file"):
        wm811k.unpack(tmp_path)


def test_only_the_matlab_file_is_unpacked(tmp_path, monkeypatch):
    with zipfile.ZipFile(tmp_path / wm811k.ZIP_FILE, "w") as z:
        z.writestr(wm811k.MEMBER, b"matlab")
        z.writestr("MIR-WM811K/Python/WM811K.pkl", b"never opened")
    content = (tmp_path / wm811k.ZIP_FILE).read_bytes()
    monkeypatch.setattr(wm811k, "SHA256", hashlib.sha256(content).hexdigest())
    monkeypatch.setattr(wm811k, "BYTES", len(content))
    wm811k.unpack(tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {wm811k.ZIP_FILE, wm811k.MATLAB_FILE} and (tmp_path / wm811k.MATLAB_FILE).read_bytes() == b"matlab"


def test_no_module_can_open_a_pickle():
    from pathlib import Path

    for path in (Path(wm811k.__file__).parent).glob("*.py"):
        code = path.read_text(encoding="utf-8")
        assert not [bad for bad in ("import pickle", "allow_pickle=True", "read_pickle") if bad in code], path.name
        assert all("weights_only=True" in line for line in code.splitlines() if "torch.load(" in line), path.name
