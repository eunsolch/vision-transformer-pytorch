"""Made-up wafer maps for the tests. They are not real data and are never used for a result."""
import numpy as np

from wafer_vit.labels import CLASSES, DEFECTIVE, NORMAL, OUTSIDE


def round_wafer(height, width):
    y, x = np.mgrid[:height, :width]
    inside = ((y - (height - 1) / 2) / (height / 2)) ** 2 + ((x - (width - 1) / 2) / (width / 2)) ** 2 <= 1
    return np.where(inside, NORMAL, OUTSIDE).astype(np.uint8)


def wafer(kind, rng, height=26, width=30):
    """A map with a simple version of a pattern: enough to tell some classes apart, and no claim about real wafers."""
    m = round_wafer(height, width)
    y, x = np.mgrid[:height, :width]
    r = np.hypot((y - height / 2) / (height / 2), (x - width / 2) / (width / 2))
    chosen = {
        "Center": r < 0.35, "Donut": (r > 0.35) & (r < 0.65), "Edge-Loc": (r > 0.7) & (x > width * 0.6) & (y > height * 0.4),
        "Edge-Ring": r > 0.8, "Loc": (abs(y - height * 0.3) < 3) & (abs(x - width * 0.35) < 3), "Near-full": rng.random(m.shape) < 0.9,
        "Random": rng.random(m.shape) < 0.4, "Scratch": abs(y - x * height / width) < 1, "none": np.zeros_like(m, bool),
    }[kind]
    noise = rng.random(m.shape) < 0.03
    m[(chosen | noise) & (m == NORMAL)] = DEFECTIVE
    return m


def collection(lots=60, per_lot=6, seed=0):
    """Maps, labels and lot names; every fourth wafer has a pattern."""
    rng = np.random.default_rng(seed)
    maps, labels, names = [], [], []
    for lot in range(lots):
        for i in range(per_lot):
            kind = CLASSES[(lot + i) % 8] if i % 4 == 0 else "none"
            maps.append(wafer(kind, rng, *((26, 30) if lot % 2 else (70, 66))))
            labels.append(CLASSES.index(kind))
            names.append(f"lot{lot + 1}")
    return maps, np.array(labels), np.array(names)


def write_matlab_file(path, records):
    """The layout of WM811K.mat: an HDF5 group of references, text as uint16 numbers, and arrays stored transposed."""
    import h5py

    with h5py.File(path, "w") as f:
        fields = ("dieSize", "failureType", "lotName", "trainTestLabel", "waferIndex", "waferMap")
        for field in fields:
            targets = np.empty((1, len(records)), dtype=h5py.ref_dtype)
            for i, record in enumerate(records):
                value, name = record[field], f"#refs#/{field}{i}"
                if isinstance(value, str) and value:
                    d = f.create_dataset(name, data=np.array([[ord(c)] for c in value], np.uint16))
                    d.attrs["MATLAB_class"] = np.bytes_(b"char")
                elif isinstance(value, str):  # an empty label is an empty number matrix there
                    d = f.create_dataset(name, data=np.zeros(2, np.uint64))
                    d.attrs["MATLAB_class"], d.attrs["MATLAB_empty"] = np.bytes_(b"double"), np.uint8(1)
                else:
                    d = f.create_dataset(name, data=np.atleast_2d(np.asarray(value)).T)
                    d.attrs["MATLAB_class"] = np.bytes_(b"uint8" if field == "waferMap" else b"double")
                targets[0, i] = d.ref
            f.create_dataset(f"data/{field}", data=targets)
