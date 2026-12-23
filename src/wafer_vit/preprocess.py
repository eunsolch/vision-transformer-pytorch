"""Wafer maps of any size become square images. The three categories are never mixed or averaged."""
from __future__ import annotations

import hashlib

import numpy as np
import torch

from .labels import DEFECTIVE, OUTSIDE


def _pad(wafer_map: np.ndarray) -> np.ndarray:
    """Empty space around the map until it is square, so that its proportions stay."""
    height, width = wafer_map.shape
    size = max(height, width)
    top, left = (size - height) // 2, (size - width) // 2
    square = np.full((size, size), OUTSIDE, np.uint8)
    square[top : top + height, left : left + width] = wafer_map
    return square


def _nearest(size_before: int, size_after: int) -> np.ndarray:
    """Which row or column each new one is taken from: the one under its center."""
    return (2 * np.arange(size_after) + 1) * size_before // (2 * size_after)


def _check(wafer_map: np.ndarray) -> None:
    if wafer_map.dtype != np.uint8:
        raise TypeError(f"a wafer map has the type uint8, got {wafer_map.dtype}")
    if wafer_map.ndim != 2 or 0 in wafer_map.shape:
        raise ValueError(f"a wafer map has rows and columns, got the shape {wafer_map.shape}")
    if wafer_map.max() > DEFECTIVE:
        raise ValueError(f"a wafer map contains only 0, 1 and 2, got {wafer_map.max()}")


def to_square_image(wafer_map: np.ndarray, size: int) -> np.ndarray:
    """Pad to a square, then resize with nearest neighbor. Small maps repeat dies, large maps lose some."""
    _check(wafer_map)
    square = _pad(wafer_map)
    index = _nearest(len(square), size)
    return square[np.ix_(index, index)]


def lost_defects(wafer_map: np.ndarray, size: int) -> int:
    """How many defective dies of the original map are nowhere in the resized one."""
    square = _pad(wafer_map)
    index = np.unique(_nearest(len(square), size))
    return int((square == DEFECTIVE).sum() - (square[np.ix_(index, index)] == DEFECTIVE).sum())


def key(wafer_map: np.ndarray) -> int:
    """A 64-bit number that is the same only for identical maps, apart from extremely unlikely collisions."""
    content = np.ascontiguousarray(wafer_map)
    return int.from_bytes(hashlib.blake2b(repr(content.shape).encode() + content.tobytes(), digest_size=8).digest(), "big")


def symmetric_key(wafer_map: np.ndarray) -> int:
    """Like ``key``, but also the same for the map rotated by 90, 180 or 270 degrees and for its mirror images."""
    return min(key(np.rot90(m, k)) for m in (wafer_map, wafer_map[:, ::-1]) for k in range(4))


def to_channels(maps: torch.Tensor) -> torch.Tensor:
    """(batch, height, width) with 0, 1, 2 to (batch, 3, height, width): outside, normal die, defective die."""
    return (maps[:, None] == torch.arange(3, device=maps.device, dtype=maps.dtype)[:, None, None]).float()


def random_symmetry(maps: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Each map in one of its eight orientations. The names of the defect classes do not depend on it."""
    out = maps.clone()
    choice = torch.randint(8, (len(maps),), generator=generator)
    for number in range(8):
        chosen = (choice == number).to(maps.device)
        m = maps[chosen]
        out[chosen] = torch.rot90(m.flip(2) if number >= 4 else m, number % 4, (1, 2))
    return out
