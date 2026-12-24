"""The model against independent references: torchvision's VisionTransformer and PyTorch's attention.

The last part puts the defects of the original models back and shows that these comparisons notice them.
"""
import copy
import math

import pytest
import torch
from torch import nn

from tests.tolerances import FLOAT32, FLOAT64, GRADIENT_FLOAT64, MPS_FLOAT32
from wafer_vit.vit import MultiHeadAttention, PatchEmbedding, ViT, ViTConfig

SMALL = ViTConfig(image_size=24, patch_size=4, channels=3, num_classes=5, hidden_size=24, depth=3, heads=4, mlp_size=48)


def filled(model, seed=0):
    """Random values everywhere, also in the parts that start at zero or one."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=generator) * 0.2 + (p.dim() == 1 and p.mean() > 0.5))
    return model.eval()


def images(count=3, config=SMALL, dtype=torch.float32, seed=1):
    return torch.randn(count, config.channels, config.image_size, config.image_size, generator=torch.Generator().manual_seed(seed), dtype=dtype)


def torchvision_name(name):
    """Our parameter name in torchvision's spelling."""
    fixed = {
        "embedding.cls_token": "class_token", "embedding.pos_embedding": "encoder.pos_embedding", "norm.weight": "encoder.ln.weight",
        "norm.bias": "encoder.ln.bias", "classifier.weight": "heads.head.weight", "classifier.bias": "heads.head.bias",
        "embedding.projection.weight": "conv_proj.weight", "embedding.projection.bias": "conv_proj.bias",
    }
    if name in fixed:
        return fixed[name]
    _, _, number, rest = name.split(".", 3)
    parts = {
        "layernorm1.": "ln_1.", "layernorm2.": "ln_2.", "mha.qkv.": "self_attention.in_proj_", "mha.output_projection.": "self_attention.out_proj.",
        "mlp.net.0.": "mlp.0.", "mlp.net.3.": "mlp.3.",
    }
    ours = next(p for p in parts if rest.startswith(p))
    return f"encoder.layers.encoder_layer_{number}.{parts[ours]}{rest.removeprefix(ours)}"


def reference(model):
    """torchvision's model with exactly the same weights."""
    torchvision = pytest.importorskip("torchvision", reason='needs the "reference" extra')
    c = model.config
    theirs = torchvision.models.VisionTransformer(
        image_size=c.image_size, patch_size=c.patch_size, num_layers=c.depth, num_heads=c.heads, hidden_dim=c.hidden_size, mlp_dim=c.mlp_size,
        num_classes=c.num_classes, norm_layer=lambda size: nn.LayerNorm(size, eps=c.layer_norm_eps),
    )
    theirs.load_state_dict({torchvision_name(name): value for name, value in model.state_dict().items()})  # strict: nothing left over
    return theirs.eval().to(next(model.parameters()).dtype)


def stages(model, x):
    """Outputs after the embedding, after every block, after the last LayerNorm, and the logits, in both spellings."""
    found, hooks = {}, []
    ours = isinstance(model, ViT)
    blocks = model.encoder.blocks if ours else model.encoder.layers
    parts = {"embedding": model.embedding.dropout if ours else model.encoder.dropout, "norm": model.norm if ours else model.encoder.ln}
    parts |= {f"block {i}": block for i, block in enumerate(blocks)}
    for name, module in parts.items():
        hooks.append(module.register_forward_hook(lambda _, __, out, name=name: found.__setitem__(name, out)))
    found["logits"] = model(x)
    for hook in hooks:
        hook.remove()
    if found["norm"].dim() == 3:
        found["norm"] = found["norm"][:, 0]
    return found


# --- Against torchvision ----------------------------------------------------------------------


@pytest.mark.parametrize("change", [{}, {"patch_size": 8}, {"patch_size": 12, "heads": 1}, {"depth": 1, "heads": 8}, {"image_size": 32}])
@pytest.mark.parametrize("dtype,limit", [(torch.float64, FLOAT64), (torch.float32, FLOAT32)])
def test_every_stage_agrees_with_torchvision(change, dtype, limit):
    config = ViTConfig(**{**SMALL.to_dict(), **change})
    model = filled(ViT(config)).to(dtype)
    x = images(config=config, dtype=dtype)
    with torch.no_grad():
        ours, theirs = stages(model, x), stages(reference(model), x)
    assert set(ours) == set(theirs) and len(ours) == config.depth + 3
    for name in ours:
        assert ours[name].shape == theirs[name].shape and (ours[name] - theirs[name]).abs().max() <= limit, name


def test_gradients_agree_with_torchvision():
    model = filled(ViT(SMALL)).double()
    theirs = reference(model)
    x, y = images(dtype=torch.float64), torch.tensor([0, 3, 4])
    for m in (model, theirs):
        nn.functional.cross_entropy(m(x), y).backward()
    other = dict(theirs.named_parameters())
    for name, p in model.named_parameters():
        assert p.grad.abs().max() > 0, name
        assert (p.grad - other[torchvision_name(name)].grad).abs().max() <= GRADIENT_FLOAT64, name


def test_gradients_agree_with_finite_differences():
    tiny = ViTConfig(image_size=4, patch_size=2, channels=1, num_classes=2, hidden_size=4, depth=1, heads=2, mlp_size=6)
    model = filled(ViT(tiny)).double()
    x = images(2, tiny, torch.float64).requires_grad_()
    names, values = zip(*((n, p.detach().clone().requires_grad_()) for n, p in model.named_parameters()))
    assert torch.autograd.gradcheck(lambda x, *v: torch.func.functional_call(model, dict(zip(names, v)), (x,)), (x, *values))


# --- Attention --------------------------------------------------------------------------------


def one_head_after_the_other(mha, x):
    """The formula of the paper, written as the loop of the original code. Its heads were right."""
    q, k, v = (part.chunk(mha.heads, dim=-1) for part in mha.qkv(x).chunk(3, dim=-1))
    out = [torch.softmax(a @ b.transpose(-1, -2) / math.sqrt(mha.head_size), dim=-1) @ c for a, b, c in zip(q, k, v)]
    return mha.output_projection(torch.cat(out, dim=-1))


@pytest.mark.parametrize("bias", [True, False])
def test_attention_agrees_with_the_formula_and_with_pytorch(bias):
    config = ViTConfig(**{**SMALL.to_dict(), "qkv_bias": bias})
    mha = filled(MultiHeadAttention(config)).double()
    x = torch.randn(2, 10, 24, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    theirs = nn.MultiheadAttention(24, 4, bias=True, batch_first=True).double().eval()
    with torch.no_grad():
        theirs.in_proj_weight.copy_(mha.qkv.weight)
        theirs.in_proj_bias.copy_(mha.qkv.bias if bias else torch.zeros(72))
        theirs.out_proj.weight.copy_(mha.output_projection.weight)
        theirs.out_proj.bias.copy_(mha.output_projection.bias)
        expected, weights = theirs(x, x, x, average_attn_weights=False)
        assert (mha(x) - expected).abs().max() <= FLOAT64
        assert (mha(x) - one_head_after_the_other(mha, x)).abs().max() <= FLOAT64
        assert (mha.attention_weights(x) - weights).abs().max() <= FLOAT64
        assert (mha.attention_weights(x).sum(-1) - 1).abs().max() <= FLOAT64


def test_attention_without_positions_does_not_depend_on_the_order():
    mha = filled(MultiHeadAttention(SMALL)).double()
    x, order = torch.randn(1, 9, 24, dtype=torch.float64), torch.randperm(9)
    assert (mha(x)[:, order] - mha(x[:, order])).abs().max() <= FLOAT64


# --- Embedding --------------------------------------------------------------------------------


def test_patches_are_cut_row_by_row_and_projected_linearly():
    embed = filled(PatchEmbedding(SMALL)).double()
    x = images(2, dtype=torch.float64)
    p, weight = SMALL.patch_size, embed.projection.weight.flatten(1)
    tokens = embed(x)
    assert tokens.shape == (2, 1 + SMALL.num_patches, 24) and SMALL.num_patches == 36
    for row, column in ((0, 0), (0, 5), (3, 2), (5, 5)):
        patch = x[:, :, row * p : (row + 1) * p, column * p : (column + 1) * p].flatten(1)
        position = 1 + row * 6 + column
        expected = patch @ weight.T + embed.projection.bias + embed.pos_embedding[0, position]
        assert (tokens[:, position] - expected).abs().max() <= FLOAT64
    assert (tokens[:, 0] - embed.cls_token[0, 0] - embed.pos_embedding[0, 0]).abs().max() <= FLOAT64


def test_moving_a_patch_changes_the_answer():
    model = filled(ViT(SMALL))
    x = torch.zeros(2, 3, 24, 24)
    x[0, :, :4, :4] = x[1, :, 12:16, 12:16] = 1
    assert (model(x)[0] - model(x)[1]).abs().max() > 1e-3


# --- Behaviour --------------------------------------------------------------------------------


def test_evaluation_is_deterministic_and_does_not_depend_on_the_batch():
    model = ViT(ViTConfig(**{**SMALL.to_dict(), "dropout": 0.5, "attention_dropout": 0.5}))
    filled(model)
    x = images(4)
    with torch.no_grad():
        assert torch.equal(model(x), model(x))
        assert (model(x)[2:3] - model(x[2:3])).abs().max() <= FLOAT32
        model.train()
        assert not torch.equal(model(x), model(x))


def test_the_start_values_follow_the_configuration():
    torch.manual_seed(0)
    model = ViT(ViTConfig(hidden_size=128, mlp_size=512, initializer_range=0.05))
    assert model.embedding.pos_embedding.std().item() == pytest.approx(0.05, rel=0.1)
    assert model.encoder.blocks[0].mlp.net[0].weight.std().item() == pytest.approx(0.05, rel=0.1)
    assert all((m.weight == 1).all() and (m.bias == 0).all() for m in model.modules() if isinstance(m, nn.LayerNorm))
    assert (model.classifier.bias == 0).all()


def test_the_parameter_count_follows_from_the_configuration():
    for c in (SMALL, ViTConfig(), ViTConfig(patch_size=4)):
        d, m = c.hidden_size, c.mlp_size
        block = (4 * d * d + 4 * d) + (2 * d * m + d + m) + 4 * d
        embedding = c.channels * c.patch_size**2 * d + d + d + (c.num_patches + 1) * d
        assert sum(p.numel() for p in ViT(c).parameters()) == embedding + c.depth * block + 2 * d + (d + 1) * c.num_classes


@pytest.mark.parametrize("change,message", [
    ({"heads": 5}, "divisible by heads"), ({"image_size": 25}, "divisible by patch_size"), ({"depth": 0}, "positive integer"),
    ({"hidden_size": 24.0}, "positive integer"), ({"heads": True}, "positive integer"), ({"dropout": 1.0}, "below 1"),
    ({"attention_dropout": -0.1}, "at least 0"), ({"layer_norm_eps": 0}, "must be above 0"), ({"initializer_range": -1}, "must be above 0"),
])
def test_impossible_settings_are_refused(change, message):
    with pytest.raises(ValueError, match=message):
        ViTConfig(**{**SMALL.to_dict(), **change})


def test_misspelled_settings_are_refused():
    with pytest.raises(TypeError, match="droput"):
        ViTConfig(droput=0.1)


@pytest.mark.parametrize("shape,message", [
    ((1, 3, 16, 36), "24x24"), ((1, 3, 25, 27), "24x24"), ((1, 1, 24, 24), "3 channels"), ((3, 24, 24), "4 dimensions"), ((0, 3, 24, 24), "at least one"),
])
def test_wrong_images_are_refused(shape, message):
    with pytest.raises(ValueError, match=message):
        ViT(SMALL)(torch.zeros(shape))


def test_integer_images_are_refused():
    with pytest.raises(TypeError, match="floating point"):
        ViT(SMALL)(torch.zeros(1, 3, 24, 24, dtype=torch.uint8))


def available(device):
    """Skip without the device, and also if PyTorch's own basic operations are wrong on it.

    That happens on the virtual Macs of GitHub Actions. On a real Apple GPU they are right, and the tests run.
    """
    if not (torch.backends.mps if device == "mps" else torch.cuda).is_available():
        pytest.skip(f"no {device} device here")
    generator = torch.Generator().manual_seed(0)
    x, weight, bias = (torch.randn(shape, generator=generator) for shape in ((8, 65, 96), (288, 96), (288,)))
    operations = {
        "linear": lambda x, w, b: nn.functional.linear(x, w, b), "matmul": lambda x, w, b: x @ x.transpose(1, 2), "softmax": lambda x, w, b: torch.softmax(x, -1)}
    wrong = {}
    for name, operation in operations.items():
        difference = (operation(x.to(device), weight.to(device), bias.to(device)).cpu() - operation(x, weight, bias)).abs().max().item()
        if difference > 0.01:
            wrong[name] = round(difference, 1)
    if wrong:
        pytest.skip(f"PyTorch itself calculates wrongly on this {device} device, by up to {wrong}")
    return device


@pytest.mark.parametrize("device", ["mps", "cuda"])
@pytest.mark.parametrize("patch", [8, 4])
def test_other_devices_give_the_same_numbers_at_every_stage(device, patch):
    config = ViTConfig(patch_size=patch)
    model, x = filled(ViT(config)), images(8, config)
    with torch.no_grad():
        expected, found = stages(model, x), stages(copy.deepcopy(model).to(available(device)), x.to(device))
    differences = {name: (found[name].cpu() - expected[name]).abs().max().item() for name in ("embedding", *(f"block {i}" for i in range(4)), "norm", "logits")}
    assert differences["logits"] <= MPS_FLOAT32, differences


@pytest.mark.parametrize("device", ["mps", "cuda"])
def test_attention_on_other_devices_agrees_with_the_formula(device):
    mha = filled(MultiHeadAttention(ViTConfig())).to(available(device))
    x = torch.randn(8, 65, 96, generator=torch.Generator().manual_seed(3)).to(device)
    with torch.no_grad():
        product, formula = mha(x).cpu(), one_head_after_the_other(mha, x).cpu()
        on_cpu = mha.cpu()(x.cpu())
    found = {"scaled_dot_product_attention": (product - on_cpu).abs().max().item(), "formula": (formula - on_cpu).abs().max().item()}
    assert max(found.values()) <= MPS_FLOAT32, found


# --- The defects of the original code, put back -----------------------------------------------


def without_final_norm(model):
    model.norm = nn.Identity()


def with_double_norm(model):
    for i, block in enumerate(model.encoder.blocks):
        block.mlp = nn.Sequential(filled(nn.LayerNorm(SMALL.hidden_size), seed=i).double(), block.mlp)


def scaled_by_full_width(model):  # Version/vit_3.py
    for block in model.encoder.blocks:
        block.mha.qkv.register_forward_hook(lambda _, __, out: torch.cat([out.chunk(3, -1)[0] / math.sqrt(SMALL.heads), *out.chunk(3, -1)[1:]], -1))


def with_approximate_gelu(model):  # the code this repository was derived from
    for block in model.encoder.blocks:
        block.mlp.net[1] = nn.GELU(approximate="tanh")


@pytest.mark.parametrize("defect", [without_final_norm, with_double_norm, scaled_by_full_width, with_approximate_gelu])
def test_the_comparison_notices_each_defect(defect):
    model = filled(ViT(SMALL)).double()
    theirs, x = reference(model), images(dtype=torch.float64)
    with torch.no_grad():
        assert (model(x) - theirs(x)).abs().max() <= FLOAT64
        defect(model)
        assert (model(x) - theirs(x)).abs().max() > 1000 * FLOAT64
