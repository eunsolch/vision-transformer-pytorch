"""The WM-811K dataset: download, check, unpack and read, without ever opening its pickle.

    python -m wafer_vit.wm811k        # about 345 MB, 3.6 GB unpacked

The zip contains the same data twice. ``WM811K.pkl`` could run any code while it is opened. ``WM811K.mat``
is an HDF5 file, which holds only data, so only that one is used.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import NamedTuple

import numpy as np

URL = "http://mirlab.org/dataSet/public/MIR-WM811K.zip"  # the server offers no HTTPS, so the checksum matters
BYTES = 344_542_743
SHA256 = "81431a81ceac0e96caef08f50aaecc4970edc56e7df7703ee17fb9e321853eef"
ZIP_FILE, MATLAB_FILE = "MIR-WM811K.zip", "WM811K.mat"
MEMBER = f"MIR-WM811K/MATLAB/{MATLAB_FILE}"
NOTICE = """MIR-WM811K dataset, Copyright 2015 Jyh-Shing Roger Jang. Its conditions ask for these citations:
[1] Ming-Ju Wu, Jyh-Shing Roger Jang, and Jui-Long Chen, "Wafer Map Failure Pattern Recognition and Similarity Ranking for
    Large-Scale Data Sets," IEEE Transactions on Semiconductor Manufacturing, vol. 28, no. 1, pp. 1-12, Feb. 2015.
[2] MIR-WM811K: Dataset for wafer map failure pattern recognition, 2015, http://mirlab.org/dataset/public/"""


class Record(NamedTuple):
    lot: str
    wafer: float
    label: str  # "" means unlabeled
    original_part: str  # "Training", "Test" or "": the split of the dataset's authors
    dies: float
    map: np.ndarray


def data_folder() -> Path:
    return Path(os.environ.get("WAFER_DATA", Path.home() / ".cache/wafer-vit"))


def download(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / ZIP_FILE
    if not target.exists():
        part = target.with_suffix(".part")
        with urllib.request.urlopen(URL, timeout=60) as source, part.open("wb") as f:
            shutil.copyfileobj(source, f, 1 << 20)
        part.rename(target)


def unpack(folder: Path) -> Path:
    """Check the zip against the recorded checksum and unpack the MATLAB file only."""
    path, target = folder / ZIP_FILE, folder / MATLAB_FILE
    with path.open("rb") as f:
        found = hashlib.file_digest(f, "sha256").hexdigest()
    if (path.stat().st_size, found) != (BYTES, SHA256):
        raise ValueError(f"{ZIP_FILE} is not the file this project was made with (SHA-256 {found})")
    if not target.exists():
        part = target.with_suffix(".part")
        with zipfile.ZipFile(path) as z, z.open(MEMBER) as source, part.open("wb") as f:
            shutil.copyfileobj(source, f, 1 << 20)
        part.rename(target)
    return target


def _text(value: np.ndarray) -> str:
    """MATLAB stores text as uint16 numbers, and an empty text as a matrix of another type."""
    return "".join(map(chr, value.ravel())) if value.dtype == np.uint16 else ""


def count(path: Path) -> int:
    import h5py

    with h5py.File(path, "r") as f:
        return f["data/waferMap"].shape[1]


def read(path: Path, start: int, stop: int) -> list[Record]:
    """The wafers from ``start`` to ``stop`` in the order of the file."""
    import h5py

    with h5py.File(path, "r") as f:
        fields = [f[f"data/{name}"][0, start:stop] for name in ("lotName", "waferIndex", "failureType", "trainTestLabel", "dieSize", "waferMap")]
        return [
            Record(_text(f[lot][()]), f[wafer][()].item(), _text(f[label][()]), _text(f[part][()]), f[dies][()].item(), f[wafer_map][()].T)
            for lot, wafer, label, part, dies, wafer_map in zip(*fields)
        ]


if __name__ == "__main__":
    download(data_folder())
    print(f"unpacked {unpack(data_folder()).name}\n\n{NOTICE}")
