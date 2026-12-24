"""The test part is opened once, by one command, for all models, and a crash cannot hide a second opening."""
import csv
import json
import shutil

import numpy as np
import pytest

pytest.importorskip("h5py", reason='needs the "data" extra')

from wafer_vit import evaluate, metrics, models, near_copies, prepare, train  # noqa: E402
from wafer_vit.labels import NONE  # noqa: E402

OPTIONS = {"seeds": (0, 1), "device": "cpu", "repeats": 50}
ALL = {f"{name}, seed {s}" for name in models.NAMES for s in (0, 1)}


@pytest.fixture
def folder(project, tmp_path):
    """The made-up project with its own copy of everything that an evaluation may write to."""
    target = tmp_path / "data"
    target.mkdir()
    for name in ("maps.npy", "wafers.npz"):
        (target / name).symlink_to(project / name)
    shutil.copytree(project / "runs", target / "runs")
    return target


@pytest.fixture
def out(folder, tmp_path):
    """A list of three near-copies. The made-up lots have none, so any three test wafers stand for them."""
    found = near_copies.write(folder, tmp_path / "out")
    assert found == []
    with (tmp_path / "out" / near_copies.FILE).open("a") as f:
        f.writelines(f"{row},lot1,1,Center,0,lot2,train,0.9\n" for row in prepare.load_part(folder, "test").rows[[0, 4, 9]])
    return tmp_path / "out"


def start(folder, out, **changes):
    return evaluate.evaluate(folder, out, train.chosen_learning_rates(folder / "runs"), **{**OPTIONS, **changes})


def read(out):
    with (out / "test_predictions.csv").open() as f:
        return json.loads((out / "test.json").read_text()), list(csv.DictReader(f))


def test_all_models_are_evaluated_once_and_together(folder, out):
    start(folder, out)
    test, (result, rows) = prepare.load_part(folder, "test"), read(out)
    assert [(int(r["row"]), r["lot"], int(r["label"])) for r in rows] == list(zip(test.rows.tolist(), test.lots.tolist(), test.labels.tolist()))
    assert set(result["models"]) == {"majority", *ALL} and set(result["comparisons"]) == {"cnn against vit-8", "vit-8 against vit-4"}
    for name, m in result["models"].items():
        right = (np.full(len(rows), NONE) if name == "majority" else np.array([int(r[name]) for r in rows])) == test.labels
        assert m["metrics"]["accuracy"] == pytest.approx(right.mean())
        assert m["without_near_copies"]["accuracy"] == pytest.approx(np.delete(right, [0, 4, 9]).mean())
    assert len(result["starts"]) == 1 and result["near_copies"] == 3
    with pytest.raises(FileExistsError, match="once"):
        start(folder, out)


def test_every_interval_can_be_calculated_again_from_the_published_files(folder, out):
    start(folder, out)
    result, rows = read(out)
    labels, lots = np.array([int(r["label"]) for r in rows]), np.array([r["lot"] for r in rows])
    keep = ~np.isin([int(r["row"]) for r in rows], near_copies.rows(out))
    for chosen, key in ((np.ones(len(rows), bool), "comparisons"), (keep, "comparisons_without_near_copies")):
        for name, published in result[key].items():
            first, second = ([np.array([int(r[f"{model}, seed {s}"]) for r in rows])[chosen] for s in (0, 1)] for model in name.split(" against "))
            assert json.loads(json.dumps(metrics.compare(labels[chosen], first, second, lots[chosen], repeats=50))) == published


@pytest.mark.parametrize("break_it, message", [
    (lambda folder, out: shutil.rmtree(folder / "runs/vit-4-lr{}-seed1"), "vit-4.*not finished"),
    (lambda folder, out: (folder / "runs/vit-4-lr{}-seed1/best.safetensors").unlink(), "No such file"),
    (lambda folder, out: shutil.copyfile(folder / "runs/vit-4-lr{}-seed0/best.safetensors", folder / "runs/vit-4-lr{}-seed1/best.safetensors"), "do not belong"),
    (lambda folder, out: (out / near_copies.FILE).unlink(), "near_copies"),
])
def test_everything_is_checked_before_the_test_part_is_opened(folder, out, monkeypatch, break_it, message):
    rate = f"{train.chosen_learning_rates(folder / 'runs')['vit-4']:g}"

    class Folder:  # fills the learning rate into the names above
        def __init__(self, path):
            self.path = path

        def __truediv__(self, name):
            return self.path / name.format(rate)

    monkeypatch.setattr(evaluate, "load_part", lambda *a: pytest.fail("the test part was opened"))
    break_it(Folder(folder), Folder(out))
    with pytest.raises((OSError, ValueError), match=message):
        start(folder, out)
    assert not (folder / evaluate.OPENED).exists()


def test_after_a_crash_only_the_missing_models_run_and_every_start_is_named(folder, out, monkeypatch):
    whole = tuple(folder.parent / name for name in ("other", "expected"))
    shutil.copytree(folder, whole[0], symlinks=True)
    shutil.copytree(out, whole[1])
    start(*whole)

    calls, scores = [], evaluate.scores

    def crash_at_the_fourth(*a):
        calls.append(1)
        if len(calls) == 4:
            raise RuntimeError("out of memory")
        return scores(*a)

    monkeypatch.setattr(evaluate, "scores", crash_at_the_fourth)
    with pytest.raises(RuntimeError, match="out of memory"):
        start(folder, out)
    start(folder, out)
    assert len(calls) == 4 + 3  # three were kept, the fourth and the last two ran afterwards
    (result, rows), (expected, expected_rows) = read(out), read(whole[1])
    assert len(result.pop("starts")) == 2 and len(expected.pop("starts")) == 1
    assert rows == expected_rows and result == expected


def test_a_crash_after_the_last_model_does_not_run_any_model_again(folder, out, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(metrics, "compare", lambda *a, **k: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            start(folder, out)
    monkeypatch.setattr(evaluate, "scores", lambda *a: pytest.fail("a model ran again"))
    start(folder, out)
    assert len(read(out)[0]["starts"]) == 2


def test_weights_cannot_be_exchanged_after_the_test_part_was_opened(folder, out, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(metrics, "compare", lambda *a, **k: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            start(folder, out)
    path = next((folder / "runs").glob("cnn-*-seed1/best.safetensors"))
    model = models.load(path)
    model.classifier.bias.data += 1
    models.save(model, "cnn", path, **models.facts(path))
    with pytest.raises(ValueError, match="other weights"):
        start(folder, out)
