"""Training on made-up wafers: it learns, it can be repeated and resumed, and it never sees the test part."""
import json

import numpy as np
import pytest
import torch

from tests.made_up import collection
from wafer_vit import models, train
from wafer_vit.labels import NONE
from wafer_vit.prepare import Part
from wafer_vit.preprocess import to_square_image


@pytest.fixture(scope="module")
def parts():
    maps, labels, lots = collection(lots=50, per_lot=8, seed=3)
    images = np.stack([to_square_image(m, 64) for m in maps])
    return [Part(images[i], labels[i], lots[i], np.array(range(len(labels)))[i]) for i in (slice(0, 280), slice(280, 400))]


SETTINGS = train.Settings(model="cnn", learning_rate=3e-3, seed=0, epochs=3, batch_size=40, device="cpu")


def test_a_short_training_beats_always_answering_none(parts, tmp_path):
    result = train.run(SETTINGS._replace(epochs=8), *parts, tmp_path)
    best = max(e["validation"]["macro_f1"] for e in result["epochs"])
    assert best > 0.6 and result["epochs"][-1]["train_loss"] < result["epochs"][0]["train_loss"]
    assert result["best_epoch"] == 1 + int(np.argmax([e["validation"]["macro_f1"] for e in result["epochs"]]))
    loaded = models.load(tmp_path / "best.safetensors")
    _, found = train.validate(loaded, parts[1], train.class_weights(parts[0].labels), "cpu")
    assert found["macro_f1"] == pytest.approx(best)


def test_the_same_seed_gives_the_same_training(parts, tmp_path):
    a, b = (train.run(SETTINGS._replace(epochs=1), *parts, tmp_path / name)["epochs"][0] for name in "ab")
    assert a["train_loss"] == b["train_loss"] and a["validation"] == b["validation"]
    other = train.run(SETTINGS._replace(epochs=1, seed=1), *parts, tmp_path / "c")["epochs"][0]
    assert other["train_loss"] != a["train_loss"]


def test_an_interrupted_training_ends_like_an_uninterrupted_one(parts, tmp_path):
    whole = train.run(SETTINGS, *parts, tmp_path / "whole")
    with pytest.raises(KeyboardInterrupt):
        train.run(SETTINGS, *parts, tmp_path / "cut", after_epoch=lambda epoch: (_ for _ in ()).throw(KeyboardInterrupt) if epoch == 2 else None)
    resumed = train.run(SETTINGS, *parts, tmp_path / "cut")
    without_time = [[{k: v for k, v in e.items() if k != "seconds"} for e in r["epochs"]] for r in (whole, resumed)]
    assert without_time[0] == without_time[1] and whole["best_epoch"] == resumed["best_epoch"]


def test_a_run_names_the_code_that_it_started_with(parts, tmp_path, monkeypatch):
    now = iter(["first", "second", "third"])
    monkeypatch.setattr(train.machine, "commit", lambda: next(now))
    assert train.run(SETTINGS._replace(epochs=2), *parts, tmp_path / "whole", after_epoch=lambda _: next(now))["commit"] == "first"


def test_a_run_continued_with_other_code_names_both(parts, tmp_path):
    def stop(_):
        raise KeyboardInterrupt

    for commit in ("a", "a", "b"):
        with pytest.raises(KeyboardInterrupt):
            train.run(SETTINGS._replace(epochs=5), *parts, tmp_path, after_epoch=stop, commit=commit)
    assert train.run(SETTINGS._replace(epochs=5), *parts, tmp_path, commit="b")["commit"] == "a, continued with b"


def test_a_folder_with_other_settings_is_refused(parts, tmp_path):
    train.run(SETTINGS._replace(epochs=1), *parts, tmp_path)
    with pytest.raises(ValueError, match="other settings"):
        train.run(SETTINGS._replace(epochs=1, learning_rate=1e-2), *parts, tmp_path)


def test_a_finished_run_is_not_repeated(parts, tmp_path):
    first = train.run(SETTINGS._replace(epochs=1), *parts, tmp_path)
    assert train.run(SETTINGS._replace(epochs=1), None, None, tmp_path) == first == json.loads((tmp_path / "run.json").read_text())


def test_rare_classes_weigh_more_and_the_average_wafer_weighs_one():
    labels = np.array([0] * 4 + [1] * 100 + [NONE] * 900)
    w = train.class_weights(labels)
    assert w[0] > w[1] > w[NONE] and w[0] / w[1] == pytest.approx(5) and w[labels].mean().item() == pytest.approx(1)
    assert w[5] == 0  # a class without a wafer has no weight


def test_the_learning_rate_rises_and_falls():
    rate = [train.learning_rate(step, 1000, 1e-3) for step in range(1000)]
    assert rate[0] < rate[25] < rate[50] == pytest.approx(1e-3, rel=0.03) and max(rate) <= 1e-3 and rate[-1] < 1e-5
    assert all(a >= b for a, b in zip(rate[50:], rate[51:]))


def test_weight_decay_spares_biases_norms_and_embeddings():
    decayed, spared = train.parameter_groups(models.build("vit-8"), 0.05)
    assert decayed["weight_decay"] == 0.05 and spared["weight_decay"] == 0
    assert all(p.dim() >= 2 for p in decayed["params"]) and len(decayed["params"]) == 1 + 4 * 4 + 1
    assert sum(p.dim() == 3 for p in spared["params"]) == 2  # [CLS] and positions


def test_training_code_never_mentions_the_test_part():
    from pathlib import Path

    code = Path(train.__file__).read_text(encoding="utf-8")
    assert '"test"' not in code and "TEST" not in code


def test_learning_rates_are_chosen_by_validation_only():
    runs = [{"settings": {"model": "cnn", "learning_rate": lr, "seed": 0}, "best_macro_f1": f} for lr, f in ((3e-4, 0.8), (1e-3, 0.9), (3e-3, 0.9))]
    assert train.choose_learning_rate(runs) == 1e-3  # the smaller one if they are equal


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no Apple GPU here")
def test_training_works_on_the_apple_gpu(parts, tmp_path):
    result = train.run(SETTINGS._replace(epochs=1, device="mps", model="vit-8"), *parts, tmp_path)
    assert np.isfinite(result["epochs"][0]["train_loss"])


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no Apple GPU here")
def test_the_apple_gpu_gets_its_memory_back_after_each_validation(parts):
    """PyTorch keeps freed memory for later. With batches of different sizes it kept 1 GB more after every epoch of ViT-4,
    until macOS ended the training."""
    model = models.build("cnn").to("mps")
    torch.zeros(50_000_000, device="mps")  # 200 MB, free again at once, but kept by PyTorch
    assert torch.mps.driver_allocated_memory() > 150e6
    train.scores(model, parts[1].maps, "mps")
    assert torch.mps.driver_allocated_memory() < 100e6
