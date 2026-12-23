"""Largest allowed absolute differences from the reference. Fixed before the first comparison was run.

They are not raised to make a test pass.
"""

FLOAT64 = 1e-10
FLOAT32 = 1e-5
GRADIENT_FLOAT64 = 1e-9
MPS_FLOAT32 = 1e-4  # Apple GPU against CPU, logits
