"""Smoke test for the ReMoT integration (CPU, no downloads).

Checks:
1. the registry transform (``resize_short_336_bicubic``, ``center_crop_336``, ``to_dtype``) equals the
   official eval preprocessing (data/augmentations.py + data/datasets.py, is_train=False: ``Resize(336, bicubic)``,
   ``CenterCrop(336)``, ``ToTensor``) bit for bit on small, non-square and large images, [3, 336, 336],
2. a tiny ``SynthScopeReMoTModel``: ``forward`` -> [B, 2] finite logits; the official shared, collapsed key layout of
   the release (one backbone slot ``.0``, one stored fusion query ``cls_token_fusion`` (1, 1, D), no auxiliary heads),
   with the query multiplicity 2 recorded,
3. equivalence with the official formulation: a vendored ``ReMoT`` with two identical slots and two identical fusion
   queries gives the same logits as the official ``share_identical_frozen_slots`` + ``prune_disabled_auxiliary_heads``
   + ``collapse_identical_fusion_queries`` of it, and as ``SynthScopeReMoTModel`` loaded strictly with the resulting
   state dict, on [0, 1] images whose views are built as the official dataset does (``Normalize`` + ``extract_dwt``),
4. the engine: ``_build_model`` dispatches ``remot``; a checkpoint in the official release format (``remot_format``,
   ``shared_metadata``, ``model``, ``args``) loads through ``_load_checkpoint`` strictly (no missing / unexpected key)
   with identical outputs, and a missing key raises; ``_fake_prob`` = softmax[:, 1],
5. ``compute_loss`` (official class-weighted cross-entropy) + backward in train mode: only ``cls_token_fusion`` and
   ``head_fusion.*`` get gradients, train mode computes the eval logits (no RoPE augmentation without ``dinov3_path``),
   a changed trainable set is refused (the official collapse guard), and the trainer's ``AIGIMetrics`` accept the
   outputs,
6. ``dinov3_path`` initialisation from a tiny random HF ``DINOv3ViTModel`` saved to a temp dir: layer scale and RoPE
   augmentation from its config; slot-0 blocks (QKV with a zero key bias), patch stem, view CLS tokens and the fusion
   query (= the DINOv3 CLS), registers and ``ln_post`` copied as the official ``init_from_dinov3`` prescribes; the DWT
   stem = the subsampled patch kernel / 4,
7. the training steps ``random_resized_crop_336_bicubic`` and ``remot_perturb`` (and the whole
   ``train_transform_list`` on a uint8 tensor) keep [3, 336, 336] and [0, 1] (the perturbation is skipped without
   kornia),
8. the full-size model (meta device) has 3,074 trainable parameters, and exactly the keys and shapes of the released
   checkpoint's ``model`` if ``$SYNTHSCOPE_CKPT_DIR/remot.pth`` exists (skipped otherwise).

The tiny models keep ``img_size`` 336, so they have the release's token layout (441 patches per view, 168 x 168 DWT
view) and the registry transform's output feeds them directly; at embed_dim 64 they run in well under a second on CPU.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import os
import sys
import tempfile
from argparse import Namespace

import torch
import torch.nn.functional as F
import torchvision.transforms as T
from omegaconf import OmegaConf
from PIL import Image
from transformers.utils import logging as hf_logging

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "interface")]

from backend.engine import Engine, _build_model, _load_checkpoint                       # noqa: E402
from backend.registry import get_spec                                                    # noqa: E402
from metrics import AIGIMetrics                                                          # noqa: E402
from models.image.remot.official.dwt import extract_dwt                                  # noqa: E402
from models.image.remot.official.init_from_dinov3 import DINOv3ViTConfig, DINOv3ViTModel  # noqa: E402
from models.image.remot.official.remot import ReMoT                                      # noqa: E402
from models.image.remot.official.weight_sharing import (                                 # noqa: E402
    collapse_identical_fusion_queries, prune_disabled_auxiliary_heads, share_identical_frozen_slots)
from models.image.remot.remot import SynthScopeReMoTModel                                # noqa: E402
from transformations import IMAGENET_MEAN, IMAGENET_STD, AIGITransformations             # noqa: E402

try:                                    # kornia: a training-only dependency (pip install ".[train]")
    import kornia
except ImportError:
    kornia = None

TINY = {"embed_dim": 64, "depth": 3, "num_heads": 4, "fusion_split_layer": 1}
READOUT = {"cls_token_fusion", "head_fusion.weight", "head_fusion.bias"}
# The official eval transform (data/augmentations.py build_pil_transform(336, False), then ToTensor in datasets.py).
OFFICIAL_EVAL = T.Compose([T.Resize(336, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(336), T.ToTensor()])
NORMALIZE = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)   # the official build_rgb_normalize
# args of the released checkpoint (the official _check_architecture fields + img_size).
RELEASE_ARGS = dict(img_size=336, model="MoT_ViT_L", n_modalities=2, dwt_wavelet="db2", fusion_mode="staged",
                    fusion_share_slot=True, fusion_bidirectional=False, num_fusion_queries=2, fusion_split_layer=9,
                    crossmodal_window=5, crossmodal_route="patch")


def noise_image(size: tuple[int, int]) -> Image.Image:
    gen = torch.Generator().manual_seed(size[0] * 7 + size[1])
    arr = torch.randint(0, 256, (size[1], size[0], 3), generator=gen, dtype=torch.uint8)
    return Image.fromarray(arr.numpy(), "RGB")


def model_config(**fields):
    return OmegaConf.create({"ModelConfig": {"model_type": "remot", "img_size": 336, "arch_overrides": TINY,
                                             **fields}})


def tiny_model(**fields) -> SynthScopeReMoTModel:
    return SynthScopeReMoTModel(model_config(**fields))


def images(n: int = 2, seed: int = 0) -> torch.Tensor:
    return torch.rand(n, 3, 336, 336, generator=torch.Generator().manual_seed(seed))


def official_views(x: torch.Tensor) -> dict:
    """The official dataset's views of [0, 1] images: Normalize for RGB, extract_dwt on the un-normalized image."""
    return {"rgb": torch.stack([NORMALIZE(im) for im in x]), "dwt": extract_dwt(x)}


def test_transform() -> None:
    print("[1] registry transform == the official eval preprocessing ...")
    tf = get_spec("remot").transform
    assert list(tf.transform_list) == ["resize_short_336_bicubic", "center_crop_336", "to_dtype"]
    sizes = [(100, 80), (640, 427), (427, 640), (1500, 1100)]
    for size in sizes:
        img = noise_image(size)
        x = tf(img)
        assert x.shape == (3, 336, 336) and x.dtype == torch.float32, size
        assert torch.equal(x, OFFICIAL_EVAL(img)), size                 # bit-exact
    print(f"    {len(sizes)} sizes equal the official pipeline")


def test_layout_and_forward() -> None:
    print("[2] tiny model: shared / collapsed key layout, forward ...")
    torch.manual_seed(0)
    model = tiny_model().eval()
    sd = model.state_dict()
    blocks = [k for k in sd if k.startswith("blocks.")]
    assert blocks and all(k.split(".")[4] == "0" for k in blocks), "one physical backbone slot"
    assert len(blocks) == TINY["depth"] * 14
    assert sd["cls_token_fusion"].shape == (1, 1, TINY["embed_dim"])
    assert not any(k.startswith(("head_rgb", "head_dwt")) for k in sd) and model.head_rgb is None
    assert model.shared_slot_mapping == (0, 0) and model._collapsed_fusion_query_count == 2
    assert {"rgb_mean", "rgb_std"}.isdisjoint(sd)
    with torch.no_grad():
        logits = model(images(3))
    assert logits.shape == (3, 2) and logits.dtype == torch.float32 and torch.isfinite(logits).all()
    print(f"    {len(sd)} tensors, logits {tuple(logits.shape)}")


def official_two_slot_model() -> ReMoT:
    """A vendored ReMoT in the official training layout (two slots, two fusion queries), both slots and both queries
    identical, readout trainable and auxiliary heads off as the official configure_readout leaves it."""
    torch.manual_seed(1)
    model = ReMoT(img_size=336, head_init_scale=0.001, **TINY)
    assert model.shared_slot_mapping == (0, 1) and model.num_fusion_queries == 2
    sd = model.state_dict()
    for key in [k for k in sd if k.startswith("blocks.") and k.split(".")[4] == "1"]:    # blocks.<i>.<part>.<name>.1
        parts = key.split(".")
        sd[key] = sd[".".join(parts[:4] + ["0"] + parts[5:])].clone()
    sd["cls_token_fusion"] = sd["cls_token_fusion"][:, :1].expand(-1, 2, -1).clone()
    sd["head_fusion.weight"] = torch.randn_like(sd["head_fusion.weight"]) * 0.5     # a non-trivial readout
    model.load_state_dict(sd, strict=True)
    model.requires_grad_(False)
    model.cls_token_fusion.requires_grad_(True)
    model.head_fusion.requires_grad_(True)
    model.configure_auxiliary_heads({"rgb": False, "dwt": False})
    return model.eval()


def test_official_equivalence() -> None:
    print("[3] == the official two-slot, two-query model and its official sharing / collapse ...")
    official = official_two_slot_model()
    x = images(2, seed=3)
    with torch.no_grad():
        two = official(official_views(x))["cls"]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        share_identical_frozen_slots(official)
    assert "physical slots 1" in out.getvalue(), out.getvalue()
    prune_disabled_auxiliary_heads(official)
    collapse_identical_fusion_queries(official)
    assert official.num_fusion_queries == 1 and official._collapsed_fusion_query_count == 2
    with torch.no_grad():
        collapsed = official(official_views(x))["cls"]
    ours = tiny_model().eval()
    ours.load_state_dict(official.state_dict(), strict=True)
    with torch.no_grad():
        mine = ours(x)
    assert torch.allclose(collapsed, two, atol=1e-5), (collapsed - two).abs().max()
    assert torch.allclose(mine, two, atol=1e-5), (mine - two).abs().max()
    assert torch.equal(mine, collapsed)
    assert torch.equal((x - ours.rgb_mean) / ours.rgb_std, official_views(x)["rgb"])     # = torchvision Normalize
    print(f"    max |diff| vs two queries {(mine - two).abs().max().item():.2e}; == the collapsed official model")


def release_checkpoint(sd: dict) -> dict:
    return {"remot_format": "remot_shared_frozen_v1",
            "shared_metadata": {"format_version": 1, "slot_mapping": [0, 0],
                                "removed_auxiliary_keys": ["head_dwt.bias", "head_dwt.weight", "head_rgb.bias",
                                                           "head_rgb.weight"],
                                "collapsed_fusion_original_count": 2, "optimizer_state_included": False},
            "model": sd, "args": Namespace(**RELEASE_ARGS)}


def test_engine_load() -> None:
    print("[4] engine: dispatch, strict load of the official release format, _fake_prob ...")
    assert isinstance(_build_model(model_config()), SynthScopeReMoTModel)
    torch.manual_seed(4)
    source = tiny_model().eval()
    with torch.no_grad():
        source.head_fusion.weight.normal_(std=0.05)
    x = images(2, seed=4)
    with torch.no_grad():
        want = source(x)
    spec = get_spec("remot")
    assert (spec.predict_kind, spec.ckpt_kind, spec.checkpoint, spec.weights) == \
        ("ce", "official_remot", "remot.pth", "official")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "remot.pth")
        torch.save(release_checkpoint(source.state_dict()), path)
        model = tiny_model()
        status = _load_checkpoint(model, dataclasses.replace(spec, checkpoint=path))
        assert "(missing=0, unexpected=0)" in status, status
        model.eval()
        with torch.no_grad():
            assert torch.equal(model(x), want)
            p = Engine(device="cpu")._fake_prob(model, spec, x)
        assert torch.allclose(p, want.softmax(dim=1)[:, 1])
        broken = {k: v for k, v in source.state_dict().items() if k != "ln_post.weight"}
        torch.save(release_checkpoint(broken), path)
        try:
            _load_checkpoint(tiny_model(), dataclasses.replace(spec, checkpoint=path))
        except RuntimeError as e:
            assert "ln_post.weight" in str(e), e
        else:
            raise AssertionError("a checkpoint without ln_post.weight loaded")
    print(f"    {status}; P(fake) {[round(v, 4) for v in p.tolist()]}")


def test_loss_and_backward() -> None:
    print("[5] compute_loss + backward: only the readout trains ...")
    torch.manual_seed(5)
    model = tiny_model()
    x, labels = images(4, seed=5), torch.tensor([0, 1, 0, 1])
    with torch.no_grad():
        eval_logits = model.eval()(x)
    model.train()
    model.zero_grad()
    out = model.compute_loss((x, labels))
    assert out["outputs"].shape == (4, 2) and torch.isfinite(out["loss"])
    assert torch.equal(out["outputs"], eval_logits), "train mode = eval logits (no RoPE augmentation, no dropout)"
    want = F.cross_entropy(out["outputs"], labels, weight=torch.tensor([1.0, 1.5]))
    assert torch.allclose(out["loss"], want)
    out["loss"].backward()
    with_grad = {n for n, p in model.named_parameters() if p.grad is not None}
    assert with_grad == READOUT, with_grad
    assert {n for n, p in model.named_parameters() if p.requires_grad} == READOUT
    metrics = AIGIMetrics(["real_accuracy", "fake_accuracy", "AP", "AUC"])
    metrics(out["outputs"].detach(), labels, torch.zeros(4, dtype=torch.long))
    values = {k: m.compute().item() for k, m in metrics.metrics_dict.items()}
    assert len(values) == 4 and all(0.0 <= v <= 1.0 for v in values.values()), values
    model.ln_post.requires_grad_(True)                  # the official guard: the trainable set may not change
    try:
        model.compute_loss((x, labels))
    except RuntimeError as e:
        assert "Trainable parameters changed" in str(e), e
    else:
        raise AssertionError("a changed trainable set was not refused")
    print(f"    loss {out['loss'].item():.4f}, gradients on {sorted(with_grad)}, AIGIMetrics {sorted(values)}")


def test_dinov3_init() -> None:
    print("[6] dinov3_path: the official init_from_dinov3 from a tiny HF DINOv3 ...")
    if DINOv3ViTModel is None:
        print("    skipped (transformers without DINOv3)")
        return
    torch.manual_seed(6)
    cfg = DINOv3ViTConfig(hidden_size=64, intermediate_size=256, num_hidden_layers=3, num_attention_heads=4,
                          num_register_tokens=4, patch_size=16, layerscale_value=0.5, pos_embed_shift=0.1,
                          pos_embed_jitter=None, pos_embed_rescale=2.0)
    hf = DINOv3ViTModel(cfg).eval()
    with torch.no_grad():
        for p in hf.parameters():                       # every tensor distinct from any default init
            p.normal_()
    hf_logging.disable_progress_bar()
    with tempfile.TemporaryDirectory() as tmp:
        hf.save_pretrained(tmp)
        with contextlib.redirect_stdout(io.StringIO()):
            model = tiny_model(dinov3_path=tmp)
            clash = tiny_model(dinov3_path=tmp, arch_overrides={**TINY, "rope_augment_shift": 0.9})
    hf_logging.enable_progress_bar()
    assert clash.rope_augment_shift == 0.1, "the DINOv3 config takes precedence over arch_overrides"
    assert (model.rope_augment_shift, model.rope_augment_jitter, model.rope_augment_rescale) == (0.1, None, 2.0)
    emb, layers = hf.embeddings, (hf.model.layer if hasattr(hf, "model") else hf.layer)
    w, b = emb.patch_embeddings.weight, emb.patch_embeddings.bias
    assert torch.equal(model.rgb_embed.proj.weight, w) and torch.equal(model.rgb_embed.proj.bias, b)
    assert torch.equal(model.dwt_embed.proj.weight, w[:, :, ::2, ::2].repeat(1, 4, 1, 1) / 4.0)
    assert torch.equal(model.dwt_embed.proj.weight[:, 3:6, 1, 2], w[:, :, 2, 4] / 4.0)        # spot check: LH band
    assert torch.equal(model.dwt_embed.proj.bias, b / 4.0)
    for name in ("cls_token_rgb", "cls_token_dwt", "cls_token_fusion"):
        assert torch.equal(getattr(model, name), emb.cls_token), name
    for name in ("register_tokens_rgb", "register_tokens_dwt"):
        assert torch.equal(getattr(model, name), emb.register_tokens), name
    assert torch.equal(model.ln_post.weight, hf.norm.weight) and torch.equal(model.ln_post.bias, hf.norm.bias)
    for block, layer in zip(model.blocks, layers):
        att = layer.attention
        assert torch.equal(block.attn.qkv_proj[0].weight,
                           torch.cat([att.q_proj.weight, att.k_proj.weight, att.v_proj.weight]))
        assert torch.equal(block.attn.qkv_proj[0].bias,
                           torch.cat([att.q_proj.bias, torch.zeros_like(att.q_proj.bias), att.v_proj.bias]))
        assert torch.equal(block.attn.out_proj[0].weight, att.o_proj.weight)
        assert torch.equal(block.ln_attn.norms[0].weight, layer.norm1.weight)
        assert torch.equal(block.ln_ffn.norms[0].bias, layer.norm2.bias)
        assert torch.equal(block.ls_attn.scales[0], layer.layer_scale1.lambda1)
        assert torch.equal(block.ls_ffn.scales[0], layer.layer_scale2.lambda1)
        assert torch.equal(block.ffn.fc1[0].weight, layer.mlp.up_proj.weight)
        assert torch.equal(block.ffn.fc2[0].bias, layer.mlp.down_proj.bias)
    assert {n for n, p in model.named_parameters() if p.requires_grad} == READOUT
    with torch.no_grad():
        assert torch.isfinite(model.eval()(images(1))).all()
    print(f"    {len(model.blocks)} blocks, stems, CLS / fusion query, registers, ln_post copied; RoPE augmentation "
          f"from the config")


def test_training_steps() -> None:
    print("[7] train steps: random_resized_crop_336_bicubic, remot_perturb ...")
    torch.manual_seed(7)
    crop = AIGITransformations(["random_resized_crop_336_bicubic"])
    assert crop(noise_image((640, 427))).size == (336, 336)
    names = list(OmegaConf.load(os.path.join(ROOT, "conf", "model", "image", "remot.yaml")).train_transform_list)
    assert names == ["random_resized_crop_336_bicubic", "random_horizontal_flip", "to_dtype", "remot_perturb"]
    if kornia is None:
        names = names[:-1]
        print("    remot_perturb skipped (kornia not installed: pip install '.[train]')")
    train = AIGITransformations(names)
    raw = torch.randint(0, 256, (3, 427, 640), generator=torch.Generator().manual_seed(7), dtype=torch.uint8)
    for _ in range(8):                                  # both branches of the random resize round trip
        x = train(raw)
        assert x.shape == (3, 336, 336) and x.dtype == torch.float32
        assert torch.isfinite(x).all() and x.min() >= 0.0 and x.max() <= 1.0
    print(f"    {names}: 8 draws of [3, 336, 336] in [0, 1]")


def test_released_layout() -> None:
    print("[8] full-size model (meta device): trainable parameters, released checkpoint layout ...")
    with torch.device("meta"):
        model = SynthScopeReMoTModel(OmegaConf.create({"ModelConfig": {"model_type": "remot"}}))
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_train == 3074, n_train
    ckpt = os.path.join(os.environ.get("SYNTHSCOPE_CKPT_DIR", ""), "remot.pth")
    if not os.path.isfile(ckpt):
        print(f"    {n_train} trainable; released layout skipped ($SYNTHSCOPE_CKPT_DIR/remot.pth not found)")
        return
    raw = torch.load(ckpt, map_location="cpu", weights_only=False, mmap=True)
    assert raw["remot_format"] == "remot_shared_frozen_v1"
    ours = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    assert ours == {k: tuple(v.shape) for k, v in raw["model"].items()}
    print(f"    {n_train} trainable; {len(ours)} tensors: same names and shapes as the release")


if __name__ == "__main__":
    test_transform()
    test_layout_and_forward()
    test_official_equivalence()
    test_engine_load()
    test_loss_and_backward()
    test_dinov3_init()
    test_training_steps()
    test_released_layout()
    print("ReMoT smoke test passed")
