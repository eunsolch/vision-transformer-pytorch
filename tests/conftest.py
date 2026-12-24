"""One small project on made-up wafers, made with the real commands: data, search, final runs, test."""
import pytest

from tests.made_up import collection, write_matlab_file
from wafer_vit.labels import CLASSES


@pytest.fixture(scope="session")
def project(tmp_path_factory):
    pytest.importorskip("h5py", reason='needs the "data" extra')
    from wafer_vit import prepare, train, wm811k

    folder = tmp_path_factory.mktemp("project")
    maps, labels, lots = collection(lots=40, per_lot=8, seed=5)
    write_matlab_file(folder / wm811k.MATLAB_FILE, [
        {"dieSize": 1.0, "failureType": CLASSES[n], "lotName": lot, "trainTestLabel": ("Training", "Test")[int(lot[3:]) % 3 == 0], "waferIndex": 1.0, "waferMap": m} for m, n, lot in zip(maps, labels, lots)])
    prepare.prepare(folder, workers=2, none_limit=100)
    parts = [prepare.load_part(folder, name) for name in ("train", "validation")]

    def run(name, rate, seed):
        settings = train.Settings(name, rate, seed, epochs=1, batch_size=80, device="cpu")
        train.run(settings, *parts, folder / "runs" / settings.folder, commit="made up")

    for name in ("cnn", "vit-8"):
        for rate in train.LEARNING_RATES:
            run(name, rate, train.SEEDS[0])
    for name, rate in train.chosen_learning_rates(folder / "runs").items():
        for seed in train.SEEDS:
            run(name, rate, seed)
    return folder
