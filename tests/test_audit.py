"""docs/audit.md describes the original code. These findings are measured again on the files from Git history."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "26986846c6254dd2aa466141a533d44625d92894"

FINDINGS = {  # line of the tool: how its value starts
    "LayerNorms in one block (the paper has 2)": "layernorm1, layernorm2, mlp.net.0",
    "LayerNorms after the last block (the paper has 1)": "0",
    "33x35 image in the 32x32 model": "works: (1, 10)",
    "a misspelled setting": "works: ViT",
    "train.py as published": "fails: ModuleNotFoundError",
    "... one training step on 5 images": "fails: ValueError",
    "... evaluating 5 images": "fails: ValueError: too many values to unpack",
    "transform of the notebook's test set": "train_transform",
    "a fixed seed in the notebook": "False",
    "batch size in the notebook, and in the README": "32, 4",
    "last line of the stored output": "Epoch: 10, Train loss: 1.2617, Test loss: 1.2531, Accuracy: 0.5504",
    "Version/vit_2.py, building the model": "fails: TypeError",
    "Version/vit_3.py, building the model": "fails: TypeError",
    "Version/vit_4.py, building the model": "works: ViT",
    "attention scale in Version/vit_3.py": "scaling = math.sqrt(self.emb_size)",
}


def test_the_audit_still_finds_every_defect():
    if subprocess.run(["git", "cat-file", "-e", COMMIT], cwd=ROOT, capture_output=True).returncode:
        pytest.skip("the first version is not in this copy; a full clone is needed")
    printed = subprocess.run([sys.executable, "tools/audit_original.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    for topic, expected in FINDINGS.items():
        line, = (x for x in printed if x.startswith(topic))
        assert line.removeprefix(topic).strip().startswith(expected), line
