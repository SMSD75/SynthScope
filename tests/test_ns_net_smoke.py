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
"""

from __future__ import annotations

import importlib.util
import os
import random
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
import transformers
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.image.ns_net import preprocess                                  # noqa: E402
from models.image.ns_net.preprocess import NSNetViews, image_seed, patch_entropies, spectral_entropy   # noqa: E402
from transformations import AIGITransformations                             # noqa: E402

# The official clone (read-only reference); $SYNTHSCOPE_NSNET_REF overrides the sibling directory.
OFFICIAL = Path(os.environ.get("SYNTHSCOPE_NSNET_REF", ROOT.parent / "nsnet_ref")) / "data" / "PatchSelectionTransform.py"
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
    try:
        t.without_resize()
    except ValueError:
        pass
    else:
        raise AssertionError("ns_net_views resizes inside: it has no native-resolution form")
    print("    ok")


if __name__ == "__main__":
    test_entropy_bit_identical()
    test_stitched_matches_official()
    test_blip_view()
    test_contract()
    test_train()
    test_registry()
    print("NS-Net smoke test passed")
