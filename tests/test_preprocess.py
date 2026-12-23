"""From a wafer map of any size to a square image with three categories."""
import numpy as np
import pytest
import torch

from tests.made_up import round_wafer, wafer
from wafer_vit import preprocess
from wafer_vit.labels import DEFECTIVE, NORMAL, OUTSIDE


def test_only_the_three_categories_come_out():
    rng = np.random.default_rng(0)
    for h, w in ((26, 30), (64, 64), (212, 84), (7, 200), (300, 202)):
        out = preprocess.to_square_image(wafer("Random", rng, h, w), 64)
        assert out.shape == (64, 64) and out.dtype == np.uint8 and set(np.unique(out)) <= {OUTSIDE, NORMAL, DEFECTIVE}


def test_a_square_map_of_the_right_size_stays_as_it_is():
    m = wafer("Scratch", np.random.default_rng(1), 64, 64)
    assert np.array_equal(preprocess.to_square_image(m, 64), m)


def test_enlarging_repeats_dies_and_loses_nothing():
    m = np.array([[0, 1], [2, 1]], np.uint8)
    assert np.array_equal(preprocess.to_square_image(m, 8), np.kron(m, np.ones((4, 4), np.uint8)))
    assert preprocess.lost_defects(wafer("Random", np.random.default_rng(2), 25, 27), 64) == 0


def test_proportions_are_kept_by_adding_empty_space():
    out = preprocess.to_square_image(np.full((10, 40), DEFECTIVE, np.uint8), 40)
    rows = np.flatnonzero((out == DEFECTIVE).any(axis=1))
    assert len(rows) == 10 and rows[0] == 15 and (out == DEFECTIVE).sum() == 400 and (out[:15] == OUTSIDE).all()


def test_shrinking_loses_dies_and_this_is_counted():
    m = np.full((128, 128), NORMAL, np.uint8)
    m[::2] = DEFECTIVE
    kept = (preprocess.to_square_image(m, 64) == DEFECTIVE).sum()
    assert preprocess.lost_defects(m, 64) == (m == DEFECTIVE).sum() - kept
    assert preprocess.lost_defects(np.full((128, 128), DEFECTIVE, np.uint8), 64) == 128 * 128 - 64 * 64


@pytest.mark.parametrize("bad,error", [
    (np.zeros((3, 3), np.int64), TypeError), (np.zeros((0, 4), np.uint8), ValueError), (np.zeros(5, np.uint8), ValueError), (np.full((3, 3), 3, np.uint8), ValueError)])
def test_unexpected_maps_are_refused(bad, error):
    with pytest.raises(error):
        preprocess.to_square_image(bad, 64)


def test_channels_keep_the_categories_apart():
    batch = torch.tensor([[[0, 1], [2, 1]]], dtype=torch.uint8)
    out = preprocess.to_channels(batch)
    assert out.shape == (1, 3, 2, 2) and out.dtype == torch.float32 and (out.sum(1) == 1).all()
    assert out[0, OUTSIDE].tolist() == [[1, 0], [0, 0]] and out[0, NORMAL].tolist() == [[0, 1], [0, 1]] and out[0, DEFECTIVE].tolist() == [[0, 0], [1, 0]]


def test_the_key_is_the_same_for_every_rotation_and_mirror_image_only():
    m = wafer("Edge-Loc", np.random.default_rng(3), 26, 30)
    turned = [np.rot90(x, k) for x in (m, m[:, ::-1]) for k in range(4)]
    assert len({t.tobytes() + bytes(t.shape) for t in turned}) == 8  # the map has no symmetry of its own
    assert len({preprocess.symmetric_key(t) for t in turned}) == 1
    other = m.copy()
    other[13, 15] = NORMAL if other[13, 15] == DEFECTIVE else DEFECTIVE
    assert preprocess.symmetric_key(other) != preprocess.symmetric_key(m)
    a = round_wafer(4, 6)
    assert preprocess.symmetric_key(a) != preprocess.symmetric_key(a.reshape(3, 8))


def test_random_symmetries_are_the_same_eight_and_repeatable():
    m = torch.from_numpy(wafer("Edge-Loc", np.random.default_rng(4), 32, 32))
    batch = m.repeat(400, 1, 1)
    out = preprocess.random_symmetry(batch, torch.Generator().manual_seed(0))
    seen = {x.numpy().tobytes() for x in out}
    expected = {np.ascontiguousarray(np.rot90(x, k)).tobytes() for x in (m.numpy(), m.numpy()[:, ::-1]) for k in range(4)}
    assert seen == expected and len(seen) == 8
    assert torch.equal(out, preprocess.random_symmetry(batch, torch.Generator().manual_seed(0)))
