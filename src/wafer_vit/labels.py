"""The nine classes of WM-811K, in a fixed order, and the three values of a wafer map."""

DEFECTS = ("Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch")
CLASSES = (*DEFECTS, "none")
NONE = CLASSES.index("none")
UNLABELED = -1  # not the same as "none": nobody has looked at these wafers

OUTSIDE, NORMAL, DEFECTIVE = 0, 1, 2  # as in the dataset's own example code


def label_number(text: str) -> int:
    """The class number for the dataset's label. An empty label means unlabeled, and anything unknown is an error."""
    if text == "":
        return UNLABELED
    if text not in CLASSES:
        raise ValueError(f"unknown label {text!r}")
    return CLASSES.index(text)
