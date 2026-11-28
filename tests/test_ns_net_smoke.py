"""Smoke test for the NS-Net integration (CPU, no downloads).

Checks the preprocessing step ``ns_net_views`` / ``ns_net_views_train`` (``models/image/ns_net/preprocess.py``):
* the vectorized patch entropies equal the official per-patch ``spectral_entropy`` bit for bit (real-looking images with
  flat regions, dark patches and sizes that are not multiples of 32),
* the stitched 224x224 patch-selection image equals the official ``PatchSelectionTransform`` output bit for bit when the
  official one runs after ``random.seed(<the crc32 seed of the image>)`` (skipped when the reference clone is absent),
  including images with fewer than 49 patches and images under 32 px,
* the BLIP view equals ``transformers.BlipImageProcessorPil`` (size 384, CLIP mean / std) exactly,
* eval is deterministic, the output contract ([2, 3, 384, 384] float32, view 1 zero outside the top-left 224x224),
  training uses the global ``random`` / torch generators like the official pipeline, and the registry step
  ``AIGITransformations(["ns_net_views"])`` returns the same tensor.

and the model ``SynthScopeNSNetModel`` (``models/image/ns_net/ns_net.py``) with a tiny random CLIP and a tiny random BLIP:
* forward on ``NSNetViews`` batches gives finite [B, 1] logits, ``compute_loss`` a finite scalar with [B, 2] outputs and
  gradients only on the LoRA tensors and the head,
* the projected features are orthogonal to the batch's text features (the null-space projection),
* ``eval()`` merges the LoRA weights (same output as the unmerged train-mode math) and ``train()`` restores them, the
  captioner stays in eval mode and frozen,
* ``state_dict()`` is always unmerged (an eval-mode one equals a train-mode one, the live weights stay merged), and a
  checkpoint saved in eval mode (as the trainer does after validation) reloads to the same logits, also into a merged model,
* the real-size model (OpenAI ViT-L/14 architecture, no download) has exactly the official checkpoint's keys and shapes
  outside ``captioner.`` and loads it (skipped when the checkpoint is absent),
* ``trainer`` and ``engine`` dispatch ``model_type: ns_net`` to the class.
"""

from __future__ import annotations

import importlib.util
import os
import random
import sys
import zlib
from pathlib import Path

import clip
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
import transformers
from omegaconf import OmegaConf
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import trainer as trainer_module                                            # noqa: E402
from interface.backend import engine                                        # noqa: E402
from models.image.ns_net import preprocess                                  # noqa: E402
from models.image.ns_net.ns_net import SupervisedContrastiveLoss, SynthScopeNSNetModel   # noqa: E402
from models.image.ns_net.preprocess import NSNetViews, image_seed, patch_entropies, spectral_entropy   # noqa: E402
from transformations import AIGITransformations                             # noqa: E402

# The official clone (read-only reference); $SYNTHSCOPE_NSNET_REF overrides the sibling directory.
OFFICIAL = Path(os.environ.get("SYNTHSCOPE_NSNET_REF", ROOT.parent / "nsnet_ref")) / "data" / "PatchSelectionTransform.py"
# The official checkpoint (read-only reference); $SYNTHSCOPE_NSNET_CKPT overrides the sibling directory.
OFFICIAL_CKPT = Path(os.environ.get("SYNTHSCOPE_NSNET_CKPT",
                                    ROOT.parent / "nsnet_ckpt" / "checkpoints" / "model_epoch_best.pth"))
# A tiny random CLIP (the ViT-L/14 constructor with small fields; the context length stays 77 for clip.tokenize) and a tiny
# random BLIP whose special-token ids fit its vocabulary.
TINY_CLIP = dict(embed_dim=32, vision_layers=2, vision_width=64, vision_patch_size=32, transformer_width=64,
                 transformer_heads=4, transformer_layers=2)
TINY_BLIP = dict(
    text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2,
                     encoder_hidden_size=32, max_position_embeddings=32, bos_token_id=2, sep_token_id=3, eos_token_id=3,
                     pad_token_id=0),
    vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, image_size=384,
                       patch_size=64, projection_dim=32),
    projection_dim=32)
CAPTIONS = ["a dog on grass", "a red car", "a plate of food", "two people at a table"]
IMAGENET = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
# (width, height): square, odd sizes, large, small, 2x2 patches, one patch, under one patch, 7x7 patches, 6x6 patches
SIZES = [(256, 256), (517, 389), (1024, 681), (200, 150), (64, 64), (45, 33), (40, 20), (224, 224), (192, 192), (130, 70)]


def synthetic_rgb(w: int, h: int, seed: int = 0) -> Image.Image:
    """A smooth gradient + noise image with a flat patch, a black corner and a noisy corner (ties and dark patches)."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    img = (128 + 60 * np.sin(x / 37.0) + 40 * np.cos(y / 23.0))[..., None] * np.array([1.0, 0.9, 0.8])
    img = img + rng.normal(0, 6, (h, w, 3))
    img[h // 4:h // 2, w // 4:w // 2] = 200
    img[:min(h, 40), :min(w, 70)] = 0
    img[-min(h, 96):, -min(w, 96):] = rng.integers(0, 256, (min(h, 96), min(w, 96), 3))
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8), "RGB")


def official_transform():
    if not OFFICIAL.is_file():
        return None
    spec = importlib.util.spec_from_file_location("nsnet_official_patch_selection", OFFICIAL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def official_entropies(arr: np.ndarray) -> np.ndarray:
    """The official per-patch loop (``PatchSelectionTransform.__call__``) on the cropped array."""
    h, w = arr.shape[0] - arr.shape[0] % 32, arr.shape[1] - arr.shape[1] % 32
    return np.array([preprocess.spectral_entropy(arr[i:i + 32, j:j + 32])
                     for i in range(0, h, 32) for j in range(0, w, 32)])


def test_entropy_bit_identical() -> None:
    print("[1] vectorized entropies == the per-patch official function, bit for bit ...")
    official = official_transform()
    for w, h in SIZES:
        for seed in range(3):
            arr = np.array(synthetic_rgb(w, h, seed))
            got, want = patch_entropies(arr), official_entropies(arr)
            assert got.dtype == want.dtype == np.float64 and got.shape == want.shape, (w, h)
            assert np.array_equal(got, want), (w, h, seed, np.abs(got - want).max())
            if official is not None and want.size:
                theirs = np.array([official.spectral_entropy(arr[i:i + 32, j:j + 32])
                                   for i in range(0, h - h % 32, 32) for j in range(0, w - w % 32, 32)])
                assert np.array_equal(got, theirs)
    # dark patches (max <= 1: not divided by 255), an all-black patch, a constant patch, and a chunked pass
    rng = np.random.default_rng(5)
    arr = rng.integers(0, 256, (96, 160, 3), dtype=np.uint8)
    arr[:32, :32] = rng.integers(0, 2, (32, 32, 3))
    arr[:32, 32:64] = 0
    arr[32:64, :32] = 255
    arr[32:64, 32:64] = rng.integers(0, 2, (32, 32, 3)) * 255
    assert np.array_equal(patch_entropies(arr), official_entropies(arr))
    assert np.array_equal(patch_entropies(arr, chunk=4), official_entropies(arr))
    assert patch_entropies(np.zeros((10, 50, 3), np.uint8)).shape == (0,)
    assert spectral_entropy(arr[:32, :32]) == official_entropies(arr)[0]
    if official is not None:                                                    # and the official function itself
        assert spectral_entropy(arr[:32, :32]) == official.spectral_entropy(arr[:32, :32])
    print(f"    equal on {len(SIZES) * 3} images + dark / flat / chunked edge cases")


def test_stitched_matches_official() -> None:
    print("[2] stitched image == official PatchSelectionTransform (same crc32-seeded shuffle) ...")
    official = official_transform()
    if official is None:
        print(f"    skipped: {OFFICIAL} not found")
        return
    views = NSNetViews()
    for w, h in SIZES:
        for seed in range(2):
            img = synthetic_rgb(w, h, seed)
            s = image_seed(img)
            assert s == zlib.crc32(np.ascontiguousarray(np.array(img)).tobytes())
            random.seed(s)
            want = official.PatchSelectionTransform(patch_size=32, num_patches=49)(img)
            got = views.select_patches(img, random.Random(s))
            assert got.size == (224, 224) and got.mode == "RGB"
            assert np.array_equal(np.array(got), np.array(want)), (w, h, seed)
            # the eval view is built from the same stitched image
            tensor = views(img)
            assert torch.equal(tensor[1, :, :224, :224], IMAGENET(T.ToTensor()(want))), (w, h, seed)
    # the shuffle matters: another seed gives another arrangement of the same patches
    img = synthetic_rgb(517, 389, 0)
    assert not np.array_equal(np.array(views.select_patches(img, random.Random(1))),
                              np.array(views.select_patches(img, random.Random(2))))
    print(f"    equal on {len(SIZES) * 2} images (incl. 1 patch, 0 patches, 36 patches, non-multiples of 32)")


def test_blip_view() -> None:
    print("[3] view 0 == transformers.BlipImageProcessorPil ...")
    processor = transformers.BlipImageProcessorPil()
    assert processor.size == {"height": 384, "width": 384}
    views = NSNetViews()
    for w, h in SIZES:
        img = synthetic_rgb(w, h, 1)
        want = processor(images=img, return_tensors="pt").pixel_values[0]
        got = views(img)[0]
        assert got.dtype == want.dtype == torch.float32 and got.shape == want.shape == (3, 384, 384)
        assert torch.equal(got, want), (w, h, (got - want).abs().max())
    gray = Image.fromarray(np.array(synthetic_rgb(100, 90).convert("L")))      # converted to RGB first
    assert torch.equal(views(gray)[0], processor(images=gray, return_tensors="pt").pixel_values[0])
    print("    exactly equal (torch.equal) on every size and on a grayscale input")


def test_contract() -> None:
    print("[4] shape / dtype / determinism / zero padding / small images ...")
    views = NSNetViews()
    for w, h in SIZES:
        img = synthetic_rgb(w, h, 2)
        a, b = views(img), views(img)
        assert a.shape == (2, 3, 384, 384) and a.dtype == torch.float32, (w, h)
        assert torch.equal(a, b), (w, h)
        assert not a[1, :, 224:].any() and not a[1, :, :, 224:].any()
        assert torch.isfinite(a).all()
    # a different image gets a different shuffle; the same pixels in another mode / object give the same one
    img = synthetic_rgb(517, 389, 3)
    assert image_seed(img) == image_seed(img.copy()) != image_seed(synthetic_rgb(517, 389, 4))
    rgba = img.convert("RGBA")
    assert torch.equal(views(rgba), views(img))
    # under 32 px: a black stitched image, normalized black
    tiny = views(synthetic_rgb(20, 20))
    assert torch.equal(tiny[1, :, :224, :224], IMAGENET(torch.zeros(3, 224, 224)))
    # eval does not touch the global random state
    state = random.getstate()
    views(img)
    assert random.getstate() == state
    print("    ok")


def test_train() -> None:
    print("[5] train: global random.shuffle, then RandomHorizontalFlip (torch RNG) of the stitched image ...")
    official = official_transform()
    train = NSNetViews(train=True)
    img = synthetic_rgb(517, 389, 6)
    flips = set()
    for seed in range(8):
        random.seed(seed)
        torch.manual_seed(seed)
        got = train(img)
        assert got.shape == (2, 3, 384, 384) and not got[1, :, 224:].any() and not got[1, :, :, 224:].any()
        assert torch.equal(got[0], NSNetViews()(img)[0])           # the BLIP view is the original, unflipped image
        if official is None:
            continue
        random.seed(seed)
        torch.manual_seed(seed)
        stitched = T.RandomHorizontalFlip()(official.PatchSelectionTransform(32, 49)(img))   # official train transform
        assert torch.equal(got[1, :, :224, :224], IMAGENET(T.ToTensor()(stitched))), seed
        random.seed(seed)
        plain = IMAGENET(T.ToTensor()(official.PatchSelectionTransform(32, 49)(img)))         # the same shuffle, no flip
        flips.add(not torch.equal(got[1, :, :224, :224], plain))
    if official is None:
        print("    official clone absent: shapes only")
        return
    assert flips == {True, False}, "8 seeds should include flipped and unflipped samples"
    print("    train matches the official pipeline under the same seeds (flipped and unflipped samples)")


def test_registry() -> None:
    print("[6] AIGITransformations(['ns_net_views']) ...")
    img = synthetic_rgb(300, 200, 7)
    t = AIGITransformations(["ns_net_views"])
    assert isinstance(t.transforms[0], NSNetViews) and not t.transforms[0].train
    assert torch.equal(t(img), NSNetViews()(img))
    tt = AIGITransformations(["ns_net_views_train"], pil_input=True)
    assert tt.transforms[0].train
    assert tt(T.PILToTensor()(img)).shape == (2, 3, 384, 384)
    outputs = []
    for source in (T.PILToTensor()(img), img):                                  # the training loaders hand over uint8 tensors
        random.seed(3)
        torch.manual_seed(3)
        outputs.append(NSNetViews(train=True)(source))
    assert torch.equal(outputs[0], outputs[1])
    try:
        t.without_resize()
    except ValueError:
        pass
    else:
        raise AssertionError("ns_net_views resizes inside: it has no native-resolution form")
    print("    ok")


def model_config(**overrides) -> OmegaConf:
    mc = {"model_type": "ns_net", "backbone_name": "clip_vitl14_lora", "clip_pretrained": False,
          "clip_config": TINY_CLIP, "blip_config": TINY_BLIP, "lora_r": 6, "lora_alpha": 6, "lora_dropout": 0.8,
          "lora_params": ["q", "k", "v"], "lora_position": "all"}
    mc.update(overrides)
    return OmegaConf.create({"ModelConfig": mc})


def views_batch(n: int = 4) -> torch.Tensor:
    return torch.stack([NSNetViews()(synthetic_rgb(300 + 20 * i, 260, i)) for i in range(n)])


def randomize_lora(model: SynthScopeNSNetModel) -> None:
    """LoRA B starts at zero (merging is then a no-op): give it values so the merge is visible."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("w_lora_B"):
                p.normal_(0, 0.2)


def test_model_forward_and_loss() -> None:
    print("[7] tiny model: forward, loss, trainable set, captioner frozen and in eval ...")
    torch.manual_seed(0)
    model = SynthScopeNSNetModel(model_config())
    x = views_batch(4)
    assert x.shape == (4, 2, 3, 384, 384)
    model.eval()
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (4, 1) and logits.dtype == torch.float32 and torch.isfinite(logits).all()
    captions = model.caption(x[:, 0])
    assert len(captions) == 4 and all(isinstance(c, str) for c in captions)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith("fc.") or n.rsplit(".", 1)[-1] in ("w_lora_A", "w_lora_B") for n in trainable)
    assert sum(n.endswith("w_lora_A") for n in trainable) == 2 * 3            # 2 vision blocks x (q, k, v)
    assert all(not p.requires_grad for n, p in model.named_parameters() if n.startswith("captioner."))
    model.train()
    assert model.training and not model.captioner.training
    model.eval()
    assert not model.captioner.training
    # the loss: finite scalar, [B, 2] = [-logit, logit], gradients on the LoRA tensors and the head only
    model.train()
    randomize_lora(model)
    out = model.compute_loss((x, torch.tensor([0, 1, 0, 1])))
    assert out["loss"].ndim == 0 and torch.isfinite(out["loss"]) and out["outputs"].shape == (4, 2)
    assert torch.equal(out["outputs"][:, 0], -out["outputs"][:, 1])
    out["loss"].backward()
    assert model.fc.weight.grad is not None and model.fc.weight.grad.abs().sum() > 0
    lora_b = [p for n, p in model.named_parameters() if n.endswith("w_lora_B")]
    assert all(p.grad is not None for p in lora_b) and any(p.grad.abs().sum() > 0 for p in lora_b)
    assert all(p.grad is None for n, p in model.named_parameters() if not p.requires_grad)
    print("    ok")


def test_supcon_loss() -> None:
    print("[8] SupervisedContrastiveLoss equals the official class ...")
    ref = Path(os.environ.get("SYNTHSCOPE_NSNET_REF", ROOT.parent / "nsnet_ref")) / "networks" / "SupervisedContrastiveLoss.py"
    torch.manual_seed(0)
    feats, labels = torch.randn(8, 16), torch.tensor([0, 1, 1, 0, 1, 0, 0, 1]).float()
    loss = SupervisedContrastiveLoss()(feats, labels)
    assert torch.isfinite(loss)
    if ref.is_file():
        spec = importlib.util.spec_from_file_location("nsnet_official_supcon", ref)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        assert torch.equal(module.SupervisedContrastiveLoss()(feats, labels), loss)
        print("    equals the official loss exactly")
    else:
        print("    (official clone absent: finiteness only)")


def test_null_space() -> None:
    print("[9] the projected features are orthogonal to the batch's text features ...")
    torch.manual_seed(1)
    model = SynthScopeNSNetModel(model_config()).eval()
    pixels = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        out = model.forward_features(pixels, CAPTIONS)
        features = model.clip_model.encode_image(pixels)
        text = model.clip_model.encode_text(clip.tokenize(CAPTIONS))
    projected = out["features_artifact"]
    scale = max(features.abs().max().item(), text.abs().max().item())
    assert (projected @ text.T).abs().max() < 1e-4 * scale * scale           # features @ P is in the null space of the texts
    U, S, Vt = torch.linalg.svd(text, full_matrices=True)
    P = Vt[int((S > 1e-10).sum()):].T @ Vt[int((S > 1e-10).sum()):]
    assert int((S > 1e-10).sum()) == 4
    assert torch.allclose(P @ P, P, atol=1e-5) and (text @ P).abs().max() < 1e-4 * scale
    assert torch.allclose(projected, features @ P, atol=1e-6)
    assert torch.equal(out["label"], model.fc(projected))
    print("    ok")


def test_lora_merge() -> None:
    print("[10] eval() merges the LoRA weights, train() restores them ...")
    torch.manual_seed(2)
    model = SynthScopeNSNetModel(model_config())
    for module in model.modules():                                             # train-mode math without the random dropout
        if isinstance(module, nn.Dropout):
            module.p = 0.0
    randomize_lora(model)
    pixels = torch.randn(4, 3, 224, 224)
    base = {k: v.clone() for k, v in model.state_dict().items()}
    model.train()
    with torch.no_grad():
        unmerged = model.forward_features(pixels, CAPTIONS)["label"]
    model.eval()
    q = "clip_model.visual.transformer.resblocks.0.attn.q_proj.weight"
    live = model.clip_model.visual.transformer.resblocks[0].attn.q_proj.weight
    assert not torch.equal(live, base[q])                                      # the live weight now holds B @ A * scaling
    merged_sd = model.state_dict()
    assert torch.allclose(merged_sd[q], base[q], atol=1e-6)                    # but the state dict is unmerged
    assert not torch.equal(live, merged_sd[q])                                 # and the live parameter was not touched
    assert torch.equal(merged_sd[q.replace("weight", "w_lora_B")], base[q.replace("weight", "w_lora_B")])
    with torch.no_grad():
        merged = model.forward_features(pixels, CAPTIONS)["label"]
    assert torch.allclose(merged, unmerged, atol=1e-5), (merged - unmerged).abs().max()
    model.eval()                                                               # idempotent: no double merge
    with torch.no_grad():
        assert torch.allclose(model.forward_features(pixels, CAPTIONS)["label"], merged, atol=1e-6)
    model.train()
    for k, v in model.state_dict().items():
        assert torch.allclose(v, base[k], atol=1e-6), k
    model.to("cpu").float().eval()                                             # what the engine does after loading
    print("    ok")


def test_state_dict_roundtrip() -> None:
    print("[10b] state_dict() is unmerged: a checkpoint saved in eval mode reloads to the same logits ...")
    torch.manual_seed(3)
    model = SynthScopeNSNetModel(model_config())
    randomize_lora(model)
    with torch.no_grad():
        for p in model.fc.parameters():
            p.normal_(0, 0.5)
    pixels = torch.randn(4, 3, 224, 224)
    model.train()
    train_sd = {k: v.clone() for k, v in model.state_dict().items()}
    model.eval()                                                               # the trainer saves right after val()
    saved = {k: v.clone() for k, v in model.state_dict().items()}
    assert set(saved) == set(train_sd)
    assert all(torch.allclose(saved[k], train_sd[k], atol=1e-6) for k in saved)           # eval == train state dict
    q_live = model.clip_model.visual.transformer.resblocks[0].attn.q_proj.weight
    assert not torch.allclose(q_live, train_sd["clip_model.visual.transformer.resblocks.0.attn.q_proj.weight"], atol=1e-4)
    with torch.no_grad():
        want = model.forward_features(pixels, CAPTIONS)["label"]
    # engine path: build in train mode, load, eval
    rebuilt = SynthScopeNSNetModel(model_config())
    rebuilt.load_state_dict(saved, strict=False)
    rebuilt.eval()
    with torch.no_grad():
        got = rebuilt.forward_features(pixels, CAPTIONS)["label"]
    assert torch.allclose(got, want, atol=1e-5), (got - want).abs().max()
    assert torch.allclose(rebuilt.clip_model.visual.transformer.resblocks[0].attn.q_proj.weight, q_live, atol=1e-6)   # merged once, not W + 2BA
    # loading unmerged weights into a model that is currently merged keeps the live weights consistent
    other = SynthScopeNSNetModel(model_config())
    randomize_lora(other)
    other.eval()
    other.load_state_dict(saved, strict=False)
    with torch.no_grad():
        got = other.forward_features(pixels, CAPTIONS)["label"]
    assert torch.allclose(got, want, atol=1e-5), (got - want).abs().max()
    other.train()                                                              # train() restores the unmerged weights
    assert all(torch.allclose(v, train_sd[k], atol=1e-6) for k, v in other.state_dict().items() if k in train_sd)
    print("    ok")


def test_official_checkpoint_layout() -> None:
    print("[11] real-size model: key set and shapes equal the official checkpoint's outside captioner. ...")
    if not OFFICIAL_CKPT.is_file():
        print("    skipped: official checkpoint not found")
        return
    model = SynthScopeNSNetModel(model_config(clip_config=None))
    state = {k: v for k, v in model.state_dict().items() if not k.startswith("captioner.")}
    official = torch.load(OFFICIAL_CKPT, map_location="cpu", weights_only=True)
    assert set(state) == set(official), (sorted(set(state) ^ set(official))[:10])
    assert all(state[k].shape == official[k].shape and state[k].dtype == official[k].dtype for k in official)
    assert sum(k.endswith(("w_lora_A", "w_lora_B")) for k in state) == 144
    result = model.load_state_dict(official, strict=False)
    assert not result.unexpected_keys and all(k.startswith("captioner.") for k in result.missing_keys)
    print(f"    {len(state)} keys identical, loaded")


def test_dispatch() -> None:
    print("[12] trainer and engine build the model for model_type ns_net ...")
    cfg = model_config()
    assert isinstance(engine._build_model(cfg), SynthScopeNSNetModel)
    assert isinstance(trainer_module.SynthScopeModelTrainer._build_model(None, cfg), SynthScopeNSNetModel)
    default = OmegaConf.load(ROOT / "conf" / "model" / "image" / "ns_net.yaml")
    assert default.model_type == "ns_net" and not default.backbone_name.startswith("CLIP:")
    assert list(default.eval_transform_list) == ["ns_net_views"] and list(default.train_transform_list) == ["ns_net_views_train"]
    print("    ok")


if __name__ == "__main__":
    test_entropy_bit_identical()
    test_stitched_matches_official()
    test_blip_view()
    test_contract()
    test_train()
    test_registry()
    test_model_forward_and_loss()
    test_supcon_loss()
    test_null_space()
    test_lora_merge()
    test_state_dict_roundtrip()
    test_official_checkpoint_layout()
    test_dispatch()
    print("NS-Net smoke test passed")
