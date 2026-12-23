"""Run the original code of this repository and print what docs/audit.md says about it.

    python tools/audit_original.py

It reads commit 2698684 from Git history (a full clone is needed), executes the original files in
memory on random weights, and downloads nothing.
"""
from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path

import torch
from torch import nn

COMMIT = "26986846c6254dd2aa466141a533d44625d92894"
ROOT = Path(__file__).resolve().parents[1]
CONFIG = {
    "patch_size": 4, "hidden_size": 48, "num_hidden_layers": 4, "num_attention_heads": 4, "intermediate_size": 192,
    "dropout": 0.0, "img_size": 32, "num_classes": 10, "channels": 3, "qkv_bias": True,
}


def source(name: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), "show", f"{COMMIT}:{name}"], check=True, capture_output=True, text=True).stdout


def run(name: str) -> dict:
    space = {"__name__": "original"}
    exec(compile(source(name), name, "exec"), space)
    return space


def outcome(action) -> str:
    try:
        return f"works: {action()}"
    except Exception as exc:
        return f"fails: {type(exc).__name__}: {str(exc)[:90]}"


def report(topic: str, value) -> None:
    print(f"{topic:<58}{value}")


def model_findings() -> dict:
    old = run("vit.py")
    ViT = old["ViT"]
    torch.manual_seed(0)
    model, images = ViT(CONFIG).eval(), torch.randn(5, 3, 32, 32)
    norms = [name for name, m in model.named_modules() if isinstance(m, nn.LayerNorm)]
    report("parameters of the CIFAR-10 model", f"{sum(p.numel() for p in model.parameters()):,}")
    report("LayerNorms in one block (the paper has 2)", ", ".join(n.removeprefix("encoder.blocks.0.") for n in norms if n.startswith("encoder.blocks.0.")))
    report("LayerNorms after the last block (the paper has 1)", sum("blocks" not in n for n in norms))
    block, tokens = model.encoder.blocks[0], torch.randn(2, 65, 48)
    with torch.no_grad():
        for norm in (block.layernorm2, block.mlp.net[0]):  # any values that training could reach
            norm.weight.normal_(1, 0.3)
            norm.bias.normal_(0, 0.3)
        once = block.mlp.net[1:](block.layernorm2(tokens))
        twice = block.mlp(block.layernorm2(tokens))
    report("the second LayerNorm changes the MLP output by up to", f"{(once - twice).abs().max():.3f} (largest value {once.abs().max():.3f})")
    query = torch.randn(1, 65, 48)
    head = model.encoder.blocks[0].mha.heads[0]
    with torch.no_grad():
        q, k, v = head.query(query), head.key(query), head.value(query)
        expected = nn.functional.scaled_dot_product_attention(q, k, v)
        report("one attention head against PyTorch, largest difference", f"{(head(query)[0] - expected).abs().max():.1e}")
    report("CLS token and positions start at zero", bool((model.embedding.cls_token == 0).all() and (model.embedding.pos_embedding == 0).all()))
    report("hidden size 50 with 4 heads, constructor", outcome(lambda: type(ViT({**CONFIG, "hidden_size": 50})).__name__))
    report("hidden size 50 with 4 heads, forward", outcome(lambda: tuple(ViT({**CONFIG, "hidden_size": 50})(images).shape)))
    report("image size 34 with patch size 4", outcome(lambda: tuple(ViT({**CONFIG, "img_size": 34})(torch.randn(1, 3, 34, 34)).shape)))
    for shape in ((16, 64), (33, 35)):
        report(f"{shape[0]}x{shape[1]} image in the 32x32 model", outcome(lambda s=shape: tuple(model(torch.randn(1, 3, *s)).shape)))
    report("a misspelled setting", outcome(lambda: type(ViT({**CONFIG, "droput": 0.5})).__name__))
    return old


def training_findings(old: dict) -> None:
    report("train.py as published", outcome(lambda: run("train.py")))
    stubs = {name: types.ModuleType(name) for name in ("utils", "data", "vit")}
    stubs["utils"].save_experiment = stubs["utils"].save_checkpoint = stubs["data"].prepare_data = None
    stubs["vit"].ViT = old["ViT"]
    before = {name: sys.modules.get(name) for name in stubs}
    sys.modules.update(stubs)
    try:
        report("... with utils.py and data.py supplied", outcome(lambda: run("train.py")))
        stubs["vit"].ViTForClassfication = old["ViT"]
        script = run("train.py")
        report("... with the class name supplied, building the model", outcome(lambda: old["ViT"](script["config"])))
    finally:
        for name, module in before.items():
            sys.modules.pop(name) if module is None else sys.modules.update({name: module})
    model = old["ViT"](CONFIG)
    trainer = script["Trainer"](model, torch.optim.SGD(model.parameters(), 0.1), nn.CrossEntropyLoss(), "audit", "cpu")
    batch = [(torch.randn(5, 3, 32, 32), torch.zeros(5, dtype=torch.long))]
    report("... one training step on 5 images", outcome(lambda: trainer.train_epoch(batch)))
    report("... evaluating 5 images", outcome(lambda: trainer.evaluate(batch)))


def notebook_findings() -> None:
    cells = json.loads(source("vit.ipynb"))["cells"]
    code = ["".join(c["source"]) for c in cells]
    data = next(c for c in code if "def data_preparation" in c)
    line = next(x.strip() for x in data.splitlines() if x.strip().startswith("test_set"))
    report("transform of the notebook's test set", "train_transform (random flips and crops)" if "transform=train_transform" in line else line)
    report("a fixed seed in the notebook", any("manual_seed" in c for c in code))
    train = next(i for i, c in enumerate(code) if "#@title Train ViT" in c)
    report("batch size in the notebook, and in the README", f"{code[train].split('batch_size = ')[1].split()[0]}, "
           f"{source('README.md').split('batch size of ')[1].split('.')[0]}")
    output = "".join("".join(o.get("text", [])) for o in cells[train]["outputs"])
    report("last line of the stored output", output.strip().splitlines()[-1])


def old_version_findings() -> None:
    stub = types.ModuleType("einops")
    stub.rearrange = stub.repeat = stub.reduce = None
    layers = types.ModuleType("einops.layers.torch")
    layers.Rearrange = layers.Reduce = type("Rearrange", (nn.Module,), {"__init__": lambda self, *a, **k: nn.Module.__init__(self)})
    names = {"einops": stub, "einops.layers": types.ModuleType("einops.layers"), "einops.layers.torch": layers, "matplotlib": types.ModuleType("matplotlib"),
             "matplotlib.pyplot": types.ModuleType("matplotlib.pyplot")}
    before = {name: sys.modules.get(name) for name in names}
    sys.modules.update(names)
    try:
        small = {"patch_size": 4, "num_classes": 10, "dim": 48, "depth": 1, "heads": 4, "mlp_dim": 192}
        report("Version/vit_2.py, building the model", outcome(lambda: run("Version/vit_2.py")["ViT"](img_size=32, **small)))
        report("Version/vit_3.py, building the model", outcome(lambda: run("Version/vit_3.py")["ViT"]()))
        report("Version/vit_4.py, building the model", outcome(lambda: type(run("Version/vit_4.py")["ViT"](image_size=32, **small)).__name__))
    finally:
        for name, module in before.items():
            sys.modules.pop(name) if module is None else sys.modules.update({name: module})
    report("attention scale in Version/vit_3.py", next(x.strip() for x in source("Version/vit_3.py").splitlines() if "scaling =" in x))
    report("einops in requirements.txt", "einops" in source("requirements.txt"))


def main() -> None:
    old = model_findings()
    training_findings(old)
    notebook_findings()
    old_version_findings()


if __name__ == "__main__":
    main()
