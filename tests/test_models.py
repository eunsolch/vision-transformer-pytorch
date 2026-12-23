"""The model registry, the CNN, and the files."""
import json

import pytest
import torch

from wafer_vit import models
from wafer_vit.cnn import WaferCNN
from wafer_vit.labels import CLASSES, NONE, UNLABELED, label_number


def test_the_models_have_a_similar_size():
    sizes = {name: models.count_parameters(models.build(name)) for name in models.NAMES}
    assert sizes == {"cnn": 391_209, "vit-8": 473_289, "vit-4": 477_897}


def test_the_two_vits_differ_only_in_the_patch_size():
    eight, four = (models.build(name).config.to_dict() for name in ("vit-8", "vit-4"))
    assert {k for k in eight if eight[k] != four[k]} == {"patch_size"} and (eight["patch_size"], four["patch_size"]) == (8, 4)


@pytest.mark.parametrize("name", models.NAMES)
def test_every_part_of_every_model_learns(name):
    torch.manual_seed(0)
    model = models.build(name)
    torch.nn.functional.cross_entropy(model(torch.rand(4, 3, 64, 64)), torch.tensor([0, 3, 8, 5])).backward()
    assert not [n for n, p in model.named_parameters() if p.grad is None or not p.grad.isfinite().all()]
    assert not [n for n, p in model.named_parameters() if p.grad.abs().max() == 0 and "qkv.bias" not in n]


@pytest.mark.parametrize("name", models.NAMES)
def test_a_saved_model_gives_the_same_answer(name, tmp_path):
    torch.manual_seed(1)
    model, x = models.build(name).eval(), torch.rand(2, 3, 64, 64)
    models.save(model, name, tmp_path / "m.safetensors", seed=1)
    loaded = models.load(tmp_path / "m.safetensors")
    assert not loaded.training and type(loaded) is type(model)
    with torch.no_grad():
        assert torch.equal(loaded(x), model(x))


def test_a_file_with_other_classes_is_refused(tmp_path):
    from safetensors.torch import save_file

    save_file({"x": torch.zeros(1)}, tmp_path / "m.safetensors", metadata={"model": "cnn", "classes": json.dumps(["a", "b"])})
    with pytest.raises(ValueError, match="other classes"):
        models.load(tmp_path / "m.safetensors")


def test_unknown_models_and_wrong_images_are_refused():
    with pytest.raises(ValueError, match="unknown model"):
        models.build("vit-16")
    with pytest.raises(ValueError, match="64x64"):
        WaferCNN()(torch.zeros(1, 3, 32, 32))


def test_labels():
    assert len(CLASSES) == 9 and CLASSES[NONE] == "none" and [label_number(c) for c in CLASSES] == list(range(9))
    assert label_number("") == UNLABELED == -1 and NONE != UNLABELED
    with pytest.raises(ValueError, match="unknown label"):
        label_number("center")
