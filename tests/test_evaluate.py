"""The test part is opened once, by one command, for all models."""
import csv
import json

import numpy as np
import pytest

h5py = pytest.importorskip("h5py", reason='needs the "data" extra')

from tests.made_up import collection, write_matlab_file  # noqa: E402
from wafer_vit import evaluate, models, prepare, train, wm811k  # noqa: E402
from wafer_vit.labels import CLASSES, NONE  # noqa: E402


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    folder = tmp_path_factory.mktemp("project")
    maps, labels, lots = collection(lots=60, per_lot=8, seed=5)
    write_matlab_file(folder / wm811k.MATLAB_FILE, [
        {"dieSize": 1.0, "failureType": CLASSES[n], "lotName": lot, "trainTestLabel": "Test", "waferIndex": 1.0, "waferMap": m} for m, n, lot in zip(maps, labels, lots)])
    prepare.prepare(folder, workers=2, none_limit=100)
    parts = [prepare.load_part(folder, name) for name in ("train", "validation")]
    for name in models.NAMES:
        for seed in (0, 1):
            train.run(train.Settings(name, 3e-3, seed, epochs=1, batch_size=40, device="cpu"), *parts, folder / "runs" / f"{name}-lr0.003-seed{seed}")
    return folder


def test_all_models_are_evaluated_once_and_together(project, tmp_path):
    chosen = {name: 3e-3 for name in models.NAMES}
    evaluate.evaluate(project, project / "runs", tmp_path, chosen, seeds=(0, 1), device="cpu", repeats=50)
    test = prepare.load_part(project, "test")
    result = json.loads((tmp_path / "test.json").read_text())
    with (tmp_path / "test_predictions.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["row"]) for r in rows] == test.rows.tolist() and [int(r["label"]) for r in rows] == test.labels.tolist()
    assert set(result["models"]) == {"majority", *(f"{name}, seed {s}" for name in models.NAMES for s in (0, 1))}
    for name, m in result["models"].items():
        predictions = np.full(len(rows), NONE) if name == "majority" else np.array([int(r[name]) for r in rows])
        assert m["metrics"]["accuracy"] == pytest.approx((predictions == test.labels).mean())
    assert set(result["comparisons"]) == {"cnn against vit-8", "vit-8 against vit-4"}
    with pytest.raises(FileExistsError, match="once"):
        evaluate.evaluate(project, project / "runs", tmp_path, chosen, seeds=(0, 1), device="cpu")


def test_a_missing_run_stops_before_the_test_part_is_opened(project, tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "load_part", lambda *a: pytest.fail("the test part was opened"))
    with pytest.raises(FileNotFoundError, match="seed7"):
        evaluate.evaluate(project, project / "runs", tmp_path, {name: 3e-3 for name in models.NAMES}, seeds=(0, 7), device="cpu")
