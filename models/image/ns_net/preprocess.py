"""NS-Net's test-time preprocessing: the BLIP caption view plus the Patch-Selection view.

The official evaluation (``test.py`` / ``validate.py`` / ``data/datasets.py`` / ``image_to_text.py`` of
github.com/HorizonTEL/NS-Net, commit 930c8aa; no licence in the repository - see LICENSES.md), per image:
  1. ``Image.open(path).convert('RGB')`` at native resolution (no resize, no crop),
  2. ``PatchSelectionTransform(patch_size=32, num_patches=49)``: crop H and W down to multiples of 32, cut 32x32 patches
     row-major, rank them by spectral entropy, keep the 24 lowest and the 25 highest, ``random.shuffle`` the 49 and paste
     them row-major into a black 224x224 image (a 7x7 grid); then ToTensor + ImageNet Normalize,
  3. a BLIP caption of the original RGB image (``Salesforce/blip-image-captioning-base``, ``BlipProcessor`` pixel
     values), which the model turns into a text embedding for the null-space projection.

``NSNetViews`` produces both inputs as one ``[2, 3, 384, 384]`` float tensor: view 0 is the BLIP pixel tensor (the
image resized to 384x384 with PIL bicubic, /255, CLIP mean / std - exactly what ``transformers.BlipImageProcessorPil``
returns, i.e. the slow ``BlipImageProcessor`` of transformers 4.x), view 1 is the normalized stitched image in its
top-left 224x224 corner, zero elsewhere. The patch entropies are the official ``spectral_entropy`` computed for all patches
at once (the same numpy operations on an array with a leading patch axis; bit-identical, see the smoke test).

The official shuffle is Python's global ``random.shuffle``, so an official score depends on the process state. At eval
time the shuffle here is seeded per image with the crc32 of its RGB bytes (deterministic, otherwise the same algorithm);
in training it is the global ``random.shuffle`` followed by the official ``RandomHorizontalFlip`` of the stitched image.
"""

from __future__ import annotations

import math
import random
import zlib

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

PATCH_SIZE = 32          # patch side of the official PatchSelectionTransform
NUM_PATCHES = 49         # 24 lowest + 25 highest entropy patches (a 7x7 grid)
STITCH_SIZE = 224        # the CLIP ViT-L/14 input
BLIP_SIZE = 384          # the BLIP input
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)    # BLIP's image_mean / image_std
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
RESCALE_FACTOR = 1 / 255                                                       # BLIP's rescale_factor
GRAY = [0.299, 0.587, 0.114]
ENTROPY_CHUNK = 64       # patches per vectorized block (small blocks stay in cache: faster than one big array)


# --- official data/PatchSelectionTransform.py ------------------------------------------------------------------------
def spectral_entropy(patch):
    """The official per-patch spectral entropy, unchanged."""
    if patch.ndim == 3:
        patch_gray = np.dot(patch[..., :3], GRAY)
    else:
        patch_gray = patch
    if patch_gray.max() > 1:
        patch_gray = patch_gray / 255.0
    f = np.fft.fft2(patch_gray)
    fshift = np.fft.fftshift(f)
    magnitude = np.abs(fshift)
    power = magnitude ** 2
    power_flat = power.flatten()
    p_norm = power_flat / (np.sum(power_flat) + 1e-12)
    ent = -np.sum(p_norm * np.log2(p_norm + 1e-12))
    return ent


def cut_patches(image_np: np.ndarray) -> np.ndarray:
    """``[H, W, 3]`` -> ``[N, 32, 32, 3]`` row-major views of the image cropped to multiples of 32."""
    height, width = image_np.shape[0] - image_np.shape[0] % PATCH_SIZE, image_np.shape[1] - image_np.shape[1] % PATCH_SIZE
    rows, cols = height // PATCH_SIZE, width // PATCH_SIZE
    grid = image_np[:height, :width].reshape(rows, PATCH_SIZE, cols, PATCH_SIZE, image_np.shape[2]).transpose(0, 2, 1, 3, 4)
    return grid.reshape(rows * cols, PATCH_SIZE, PATCH_SIZE, grid.shape[-1])


def patch_entropies(image_np: np.ndarray, chunk: int = ENTROPY_CHUNK) -> np.ndarray:
    """``spectral_entropy`` of every patch (row-major), as one float64 array equal bit for bit to the per-patch loop."""
    patches = cut_patches(image_np)
    entropies = np.zeros(len(patches))
    for start in range(0, len(patches), chunk):
        block = patches[start:start + chunk]
        gray = np.dot(block[..., :3], GRAY)
        bright = gray.reshape(len(block), -1).max(axis=1) > 1                     # official: per patch, not per image
        gray = np.where(bright[:, None, None], gray / 255.0, gray)
        power = np.abs(np.fft.fftshift(np.fft.fft2(gray, axes=(-2, -1)), axes=(-2, -1))) ** 2
        power = power.reshape(len(block), -1)
        p_norm = power / (np.sum(power, axis=1)[:, None] + 1e-12)
        entropies[start:start + chunk] = -np.sum(p_norm * np.log2(p_norm + 1e-12), axis=1)
    return entropies


def image_seed(image: Image.Image) -> int:
    """The eval shuffle seed: crc32 of the RGB uint8 bytes of the (uncropped) image."""
    return zlib.crc32(np.ascontiguousarray(np.array(image.convert("RGB"))).tobytes())


class NSNetViews:
    """PIL image (or a uint8 ``[3, H, W]`` tensor) -> ``[2, 3, 384, 384]`` float32: view 0 = the BLIP input, view 1 = the
    Patch-Selection image."""

    def __init__(self, train: bool = False):
        self.train = train
        self.flip = transforms.RandomHorizontalFlip()                              # official, p=0.5 (training only)
        self.normalize = transforms.Compose([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    @staticmethod
    def select_patches(image: Image.Image, rng) -> Image.Image:
        """The official ``PatchSelectionTransform.__call__``: the stitched 224x224 RGB image. ``rng`` supplies the
        shuffle (``random.Random(seed)``, or the ``random`` module for the official global state)."""
        image_np = np.array(image)
        patches = cut_patches(image_np)
        height, width = image_np.shape[0] - image_np.shape[0] % PATCH_SIZE, image_np.shape[1] - image_np.shape[1] % PATCH_SIZE
        cols = width // PATCH_SIZE
        patches = [(patch, (k // cols * PATCH_SIZE, k % cols * PATCH_SIZE)) for k, patch in enumerate(patches)]

        half_low = NUM_PATCHES // 2
        half_high = NUM_PATCHES - half_low
        sorted_indices = np.argsort(patch_entropies(image_np))
        selected_indices = np.concatenate([sorted_indices[:half_low], sorted_indices[-half_high:]])
        selected_patches = [patches[i] for i in selected_indices]
        rng.shuffle(selected_patches)

        stitched = np.zeros((STITCH_SIZE, STITCH_SIZE, 3), dtype=np.uint8)
        grid_size = int(math.sqrt(NUM_PATCHES))
        for idx, (patch, _) in enumerate(selected_patches):
            row = (idx // grid_size) * PATCH_SIZE
            col = (idx % grid_size) * PATCH_SIZE
            stitched[row:row + PATCH_SIZE, col:col + PATCH_SIZE] = patch
        return Image.fromarray(stitched)

    @staticmethod
    def blip_view(image: Image.Image) -> torch.Tensor:
        """``BlipImageProcessorPil``: PIL bicubic resize to 384x384, x 1/255 (float64 -> float32), CLIP mean / std."""
        resized = np.array(image.resize((BLIP_SIZE, BLIP_SIZE), resample=Image.BICUBIC))
        pixels = (resized.astype(np.float64) * RESCALE_FACTOR).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(((pixels - CLIP_MEAN) / CLIP_STD).transpose(2, 0, 1)))

    def __call__(self, image: Image.Image | torch.Tensor) -> torch.Tensor:
        if isinstance(image, torch.Tensor):                                        # the training loaders decode uint8 [3, H, W]
            image = transforms.functional.to_pil_image(image)
        image = image.convert("RGB")
        stitched = self.select_patches(image, random if self.train else random.Random(image_seed(image)))
        if self.train:
            stitched = self.flip(stitched)
        patches = F.pad(self.normalize(stitched), (0, BLIP_SIZE - STITCH_SIZE, 0, BLIP_SIZE - STITCH_SIZE))
        return torch.stack([self.blip_view(image), patches])

    def __repr__(self) -> str:
        return f"NSNetViews(train={self.train})"
