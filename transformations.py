import math
import random
import re
from io import BytesIO

import cv2
import numpy as np
import torch
import torchvision.transforms as v1
import torchvision.transforms.functional as TF
import torchvision.transforms.v2 as v2
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision import tv_tensors

from models.image.aide.official_arch import AIDEFiveView
from models.image.cure.preprocess import CuReTransform
from models.image.effort.preprocess import Cv2SquareResize
from models.image.ltf.preprocess import LTFViews
from models.image.mirror.preprocess import MirrorEvalTransform
from models.image.moejepa.preprocess import VJEPA2ImageTransform
from models.image.ns_net.preprocess import NSNetViews
from models.image.probe.preprocess import ProbePad, SlidingPatches
from models.image.remot.official.augmentations import TensorPerturbations
from models.video.nsg_vd.preprocess import NSGVDFrame

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
CLIP_MEAN, CLIP_STD = [0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711]
DINOV3_MEAN, DINOV3_STD = [0.430, 0.411, 0.296], [0.213, 0.156, 0.143]
SQUARE_RESIZES = (224, 256, 336, 512)        # resize_<n>: both sides to n (aspect not kept)
SHORT_RESIZES = (256, 336, 384, 448)         # resize_short_<n>: shorter side to n
CROPS = (224, 256, 336, 384, 448, 504)       # center_crop_<n> (zero-padded when the image is smaller)
# The sized resize / crop names and their allowed sizes; a resize may end in "_bicubic" (default: bilinear).
_SIZED = re.compile(r"(resize_short|resize|center_crop)_([1-9]\d*)(_bicubic)?")
_SIZES = {"resize_short": SHORT_RESIZES, "resize": SQUARE_RESIZES, "center_crop": CROPS}
# Name prefixes of steps that resize inside (whole official pipelines, SPAI's cap, aide_five_view*): an eval list holding
# one has no native-resolution form.
_RESIZING_STEPS = ("cap_long_side_1024", "effort_cv2_resize_224", "cure_eval", "mirror_eval", "vjepa2_processor",
                   "aide_five_view", "translate_duplicate", "ltf_views", "ns_net_views", "nsgvd_frame")


class CNNDetAugment:
    """The blur + JPEG augmentation of the CNNDetection code base (``data_augment``), which CNNDetection, D3QE and other
    detectors built on it train with: with probability ``blur_prob`` a Gaussian blur (scipy, sigma drawn from
    ``blur_sig``, in place per channel), then with probability ``jpg_prob`` a JPEG round trip (cv2 or PIL, quality drawn
    from ``jpg_qual``). Ops copied from D3QE's data/process.py; takes and returns a uint8 [3, H, W] tensor."""

    def __init__(self, blur_prob, blur_sig, jpg_prob, jpg_method, jpg_qual):
        self.blur_prob, self.blur_sig = blur_prob, list(blur_sig)
        self.jpg_prob, self.jpg_method, self.jpg_qual = jpg_prob, list(jpg_method), list(jpg_qual)

    @staticmethod
    def _sample_continuous(s):
        return s[0] if len(s) == 1 else random.random() * (s[1] - s[0]) + s[0]

    @staticmethod
    def _cv2_jpg(img, quality):
        _, encimg = cv2.imencode(".jpg", img[:, :, ::-1], [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return cv2.imdecode(encimg, 1)[:, :, ::-1]

    @staticmethod
    def _pil_jpg(img, quality):
        out = BytesIO()
        Image.fromarray(img).save(out, format="jpeg", quality=quality)
        img = np.array(Image.open(out))
        out.close()
        return img

    def __call__(self, image):
        img = np.ascontiguousarray(image.permute(1, 2, 0).numpy() if isinstance(image, torch.Tensor) else np.array(image))
        if random.random() < self.blur_prob:
            sig = self._sample_continuous(self.blur_sig)
            for c in range(3):
                gaussian_filter(img[:, :, c], output=img[:, :, c], sigma=sig)
        if random.random() < self.jpg_prob:
            method = random.choice(self.jpg_method)
            quality = random.choice(self.jpg_qual)
            img = self._cv2_jpg(img, quality) if method == "cv2" else self._pil_jpg(img, quality)
        return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).contiguous()


class RandomMask:
    def __init__(self, ratio=(0.0, 0.75), patch_size=16, p=0.5):
        self.ratio = ratio
        self.patch_size = patch_size
        self.p = p

    def __call__(self, tensor):
        if random.random() > self.p:
            return tensor

        _, height, width = tensor.shape
        ratio = random.uniform(*self.ratio)
        num_masks = int((height * width * ratio) / (self.patch_size ** 2))
        mask = torch.ones((height, width), dtype=tensor.dtype, device=tensor.device)
        max_top = max((height // self.patch_size) - 1, 0)
        max_left = max((width // self.patch_size) - 1, 0)

        positions = set()
        while len(positions) < num_masks:
            top = random.randint(0, max_top) * self.patch_size
            left = random.randint(0, max_left) * self.patch_size
            positions.add((top, left))

        for top, left in positions:
            mask[top:top + self.patch_size, left:left + self.patch_size] = 0
        return tensor * mask.expand_as(tensor)


class ToFloat:
    """``to_dtype``: an image as a float tensor in [0, 1]. A PIL image goes through ``ToTensor`` (what the inference
    transforms always used, so their pixels are unchanged); a uint8 tensor (the training loaders) through
    ``ToDtype(float32, scale=True)``."""

    def __init__(self):
        self._tensor = v2.ToDtype(torch.float32, scale=True)

    def __call__(self, image):
        return TF.to_tensor(image) if isinstance(image, Image.Image) else self._tensor(image)

    def __repr__(self):
        return "ToFloat()"


class AIDEPerturbation:
    """AIDE's training perturbations (official ``data/datasets.py``): ``Perturbations = ImageSequential(RandomGaussianBlur(
    (3, 3), sigma=(0.1, 3.0), p=0.1), RandomJPEG((30, 100), p=0.1))`` from kornia, applied to the ``ToTensor`` image at
    NATIVE resolution before the DCT patch selection. ``kind`` is ``"blur"`` or ``"jpeg"``: the two steps are separate
    transform names (``aide_blur``, ``aide_jpeg``), and in this order they draw the same random numbers as the
    sequential container (tests/test_model_transforms.py checks it). Takes a PIL image or a uint8 / float ``[3, H, W]``
    tensor and returns a float ``[3, H, W]`` tensor in [0, 1].

    kornia's JPEG codec raises on a side that is not a multiple of 16, which most ImageNet reals are (500x375, ...): the
    official code would crash on those images, so a selected image is edge-padded to a multiple of 16 and cropped back
    after the codec (a JPEG encoder pads the same way), and an image whose sides are multiples of 16 is untouched.
    kornia (the official ``kornia==0.7.2``) is imported when the step is built, so only AIDE training needs it."""

    def __init__(self, kind: str):
        if kind not in ("blur", "jpeg"):
            raise ValueError(f"AIDEPerturbation kind must be 'blur' or 'jpeg', got {kind!r}")
        import kornia.augmentation as K
        self.kind = kind
        self.aug = (K.RandomGaussianBlur(kernel_size=(3, 3), sigma=(0.1, 3.0), p=0.1) if kind == "blur"
                    else K.RandomJPEG(jpeg_quality=(30, 100), p=0.1))

    def __call__(self, image):
        if isinstance(image, Image.Image):
            x = TF.to_tensor(image)
        else:                                              # uint8 tensor: exactly ToTensor's /255; float: unchanged
            x = image.float().div(255) if image.dtype == torch.uint8 else image
        if self.kind == "jpeg":
            h, w = x.shape[-2:]
            pad_h, pad_w = -h % 16, -w % 16
            if pad_h or pad_w:
                x = torch.nn.functional.pad(x[None], (0, pad_w, 0, pad_h), mode="replicate")[0]
                return self.aug(x)[0, :, :h, :w].contiguous()
        return self.aug(x)[0]

    def __repr__(self):
        return f"AIDEPerturbation({self.kind!r})"


class TranslateDuplicate:
    """``translate_duplicate_<n>``: a PIL image whose shorter side is below ``size`` is tiled with copies of itself until both
    sides reach ``size`` (ceil(size / side) copies per axis, pasted from the top-left corner); larger images pass unchanged.
    Verbatim from the Effort UniversalFakeDetect_Benchmark ``validate.py`` / ``data/datasets.py`` ``translate_duplicate``
    (YZY-stack/Effort-AIGI-Detection), called there as ``translate_duplicate(img, 256)`` before ``CenterCrop(224)``."""

    def __init__(self, size: int):
        self.size = size

    def __call__(self, img):
        if min(img.size) < self.size:
            width, height = img.size
            new_width = width * math.ceil(self.size / width)
            new_height = height * math.ceil(self.size / height)
            new_img = Image.new("RGB", (new_width, new_height))
            for i in range(0, new_width, width):
                for j in range(0, new_height, height):
                    new_img.paste(img, (i, j))
            return new_img
        return img

    def __repr__(self):
        return f"TranslateDuplicate({self.size})"


class CapLongSide:
    """Downscale a PIL image (keeping aspect, min side 224) only if its long side exceeds ``max_side``; otherwise
    leave it at native resolution (SPAI's any-resolution path)."""

    def __init__(self, max_side: int):
        self.max_side = max_side

    def __call__(self, im):
        w, h = im.size
        if max(w, h) > self.max_side:
            s = self.max_side / max(w, h)
            im = im.resize((max(int(w * s), 224), max(int(h * s), 224)))
        return im

    def __repr__(self):
        return f"CapLongSide({self.max_side})"


def moejepa_augment() -> v1.Compose:
    """MoE-JEPA's training augmentation, verbatim from the official ``train/train.py`` (``augment_transform``), applied
    to the RGB PIL image before the V-JEPA 2 processor on both the train and the validation split."""
    return v1.Compose([
        v1.RandomHorizontalFlip(p=0.5),
        v1.RandomRotation(degrees=15),
        v1.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    ])


class AIGITransformations:
    """A named preprocessing pipeline. Each detector's lists live in its model config (``conf/model/.../<model>.yaml``:
    ``eval_transform_list``, ``train_transform_list``, optional ``val_transform_list``); the same names build the
    inference transform (PIL in) and the training transforms (uint8 tensors in).

    With ``pil_input=True`` a uint8 ``[3, H, W]`` image tensor (what the training loaders decode) is converted to a PIL
    image first, so the pipeline runs exactly the inference code; ``[T, C, H, W]`` video clips are left as they are."""

    def __init__(self, transform_list: list[str], pil_input: bool = False):
        self.transform_list = transform_list
        self.pil_input = pil_input
        self.transforms = [self._create_transform(transform) for transform in self.transform_list]

    def _create_transform(self, transform_name: str):
        sized = _SIZED.fullmatch(transform_name)
        if sized:
            kind, n, bicubic = sized.group(1), int(sized.group(2)), bool(sized.group(3))
            if n not in _SIZES[kind] or (bicubic and kind == "center_crop"):
                raise ValueError(f"Invalid transform name: {transform_name}")
            interp = v2.InterpolationMode.BICUBIC if bicubic else v2.InterpolationMode.BILINEAR
            if kind == "resize_short":                     # e.g. VINA: resize_short_256_bicubic
                return v2.Resize(n, interpolation=interp)
            if kind == "resize":                           # square, e.g. NPR/FatFormer (Resize((256, 256))), OmniAID
                return v2.Resize((n, n), interpolation=interp)
            return v2.CenterCrop(n)
        elif transform_name == "cap_long_side_1024":       # SPAI: native resolution, long side capped at 1024 (PIL)
            return CapLongSide(1024)
        elif transform_name == "translate_duplicate_256":  # Effort UFD benchmark: tile an image shorter than 256 (PIL)
            return TranslateDuplicate(256)
        elif transform_name == "to_tensor":
            return v2.ToTensor()
        elif transform_name == "to_image":                 # PIL -> uint8 tensor (v2.ToImage), so a following to_dtype
            return v2.ToImage()                            # is v2.ToDtype(float32, scale=True), bit-exact (VINA)
        elif transform_name == "to_dtype":
            return ToFloat()
        elif transform_name == "gaussian_blur":
            return v2.RandomApply(
                [v2.GaussianBlur(kernel_size=11, sigma=(1e-3, 3.0))], p=0.5
            )
        elif transform_name == "random_horizontal_flip":
            return v2.RandomHorizontalFlip(p=0.5)
        elif transform_name == "random_vertical_flip":
            return v2.RandomVerticalFlip(p=0.5)
        elif transform_name == "blur_jpeg_cnndet":         # CNNDetection/D3QE training: blur 0.1 (sigma 0-3), JPEG 0.1 (cv2/pil, q30-100)
            return CNNDetAugment(0.1, (0.0, 3.0), 0.1, ("cv2", "pil"), range(30, 101))
        elif transform_name == "blur_jpeg_cnndet_val":     # the same on the validation split, fixed: sigma 1.5, PIL q65
            return CNNDetAugment(0.1, (1.5,), 0.1, ("pil",), (65,))
        elif transform_name == "jpeg_compression":
            return v2.RandomApply([v2.JPEG(quality=(30, 100))], p=0.5)
        elif transform_name == "random_crop_224":
            return v2.RandomCrop(size=(224, 224))
        elif transform_name == "random_crop_256":
            return v2.RandomCrop(size=(256, 256))
        elif transform_name == "random_crop_256_pad":
            return v2.RandomCrop(size=(256, 256), pad_if_needed=True)
        elif transform_name == "random_crop_384":
            return v2.RandomCrop(size=(384, 384))
        elif transform_name == "random_crop_448":
            return v2.RandomCrop(size=(448, 448))
        elif transform_name == "random_resized_crop_336_bicubic":   # ReMoT: official RandomResizedCrop, scale 0.8-1
            return v2.RandomResizedCrop(336, scale=(0.8, 1.0), interpolation=v2.InterpolationMode.BICUBIC)
        elif transform_name == "random_crop_384_pad":
            return v2.RandomCrop(size=(384, 384), pad_if_needed=True)
        elif transform_name == "pad_random_crop_224":      # PGC: pad-then-crop 224 (official PadRandomCrop)
            return v2.RandomCrop(size=(224, 224), pad_if_needed=True)
        elif transform_name == "random_rotation_180":
            return v2.RandomRotation(180)
        elif transform_name == "color_jitter_safe":
            return v2.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5)
        elif transform_name == "color_jitter_pgc":         # PGC: official RandomApply(ColorJitter, p=0.2)
            return v2.RandomApply([v2.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05)], p=0.2)
        elif transform_name == "random_mask_safe":
            return RandomMask(ratio=(0.0, 0.75), patch_size=16, p=0.5)
        elif transform_name in ("aide_blur", "aide_jpeg"):
            # AIDE training: kornia Gaussian blur (3x3, sigma 0.1-3, p 0.1) then JPEG (QF 30-100, p 0.1) at native
            # resolution, as the official Perturbations; goes before aide_five_view_train.
            return AIDEPerturbation(transform_name.removeprefix("aide_"))
        elif transform_name == "remot_perturb":
            # ReMoT training: the official TensorPerturbations (a random resize round trip, then kornia blur / JPEG /
            # noise in random order) on the float [3, H, W] image in [0, 1]; goes after to_dtype. Imports kornia.
            return TensorPerturbations()
        elif transform_name == "aide_five_view":
            # AIDE native-resolution 5-view preprocessing: PIL/tensor -> [5,3,256,256] (DCT patch
            # selection at native res, then resize the selected patches). Must be the LAST transform.
            return AIDEFiveView()
        elif transform_name == "aide_five_view_train":
            # Same, but caps the long side at 1024 before the DCT to bound dataloader-worker memory
            # on large reals (training only; inference uses the uncapped aide_five_view).
            return AIDEFiveView(max_side=1024)
        # normalize_dinov2: the earlier name of normalize_imagenet (DINOv2 uses ImageNet statistics), kept for old configs.
        elif transform_name in ("normalize_imagenet", "normalize_dinov2"):
            return v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        elif transform_name == "normalize_clip":
            return v2.Normalize(mean=CLIP_MEAN, std=CLIP_STD)
        elif transform_name == "normalize_dinov3":
            return v2.Normalize(mean=DINOV3_MEAN, std=DINOV3_STD)
        # Whole official eval pipelines that are not a chain of the steps above (PIL in, normalized tensor out).
        elif transform_name == "effort_cv2_resize_224":    # Effort (DeepfakeBench load_rgb): cv2 bicubic squash, PIL out
            return Cv2SquareResize(224)
        elif transform_name == "cure_eval":                # CuRe: PNG->JPEG96, 390 crop, 336 resize, JPEG70, mean=std=0.5
            return CuReTransform()
        elif transform_name == "mirror_eval":              # MIRROR: short side >512 -> 512, center 224, PNG/BMP->JPEG96 (PIL out)
            return MirrorEvalTransform()
        elif transform_name == "vjepa2_processor":         # MoE-JEPA: the V-JEPA 2 video processor on one frame
            return VJEPA2ImageTransform()
        elif transform_name == "moejepa_augment":          # MoE-JEPA training (official augment_transform, torchvision
            return moejepa_augment()                       # v1): flip, rotate 15, color jitter; PIL in, PIL out
        elif transform_name == "nsgvd_frame_224":          # NSG-VD: PIL LANCZOS 224x224 squash, /255, no norm
            return NSGVDFrame(224)
        elif transform_name == "ltf_views":                # LTF: global view + native-res 224 tiles, [1 + tiles, 3, 224, 224]
            return LTFViews()
        elif transform_name == "ns_net_views":             # NS-Net: BLIP view + Patch-Selection 224 (crc32-seeded shuffle), [2, 3, 384, 384]
            return NSNetViews()
        elif transform_name == "ns_net_views_train":       # the same with the global random shuffle and the horizontal flip (PIL in)
            return NSNetViews(train=True)
        # PROBE (official evaluate_dino.py / evaluate_resnet.py): pad_image to the crop size ('repeat' tiles a small
        # image with copies of itself, 'pad' pastes it on a black square), then the normalized image's non-overlapping
        # patches.
        elif transform_name == "probe_pad_repeat_336":     # PIL out
            return ProbePad(336, "repeat")
        elif transform_name == "probe_pad_224":            # PIL out
            return ProbePad(224, "pad")
        elif transform_name in ("sliding_patches_336", "sliding_patches_224"):   # [3, H, W] -> [N, 3, n, n]
            return SlidingPatches(int(transform_name.rsplit("_", 1)[1]))
        else:
            raise ValueError(f"Invalid transform name: {transform_name}")

    def geometric_steps(self) -> list:
        """The ``resize_*`` / ``center_crop_*`` steps, in order (they take PIL images too: the web overlay's geometry)."""
        return [t for name, t in zip(self.transform_list, self.transforms) if _SIZED.fullmatch(name)]

    def normalize_step(self):
        """The ``Normalize`` step (its ``mean`` / ``std``; for ``ltf_views`` the one inside the step), or None for
        pipelines that feed [0, 1] pixels (or normalize inside another custom step)."""
        for t in self.transforms:
            if isinstance(t, v2.Normalize):
                return t
            if isinstance(t, LTFViews):
                return t.normalize
        return None

    def without_resize(self) -> "AIGITransformations":
        """The same pipeline without its ``resize_*`` / ``center_crop_*`` steps, to score images at native resolution.
        Raises ValueError when a remaining step resizes by itself, as the result would then not be native."""
        kept = [name for name in self.transform_list if not _SIZED.fullmatch(name)]
        resizing = [name for name in kept if name.startswith(_RESIZING_STEPS)]
        if resizing:
            raise ValueError(f"{self}: {resizing} resize the image themselves, so it has no native-resolution form")
        return AIGITransformations(kept, pil_input=self.pil_input)

    def __repr__(self):
        return f"AIGITransformations({self.transform_list})"

    def __call__(self, image):
        # A 4D [T, C, H, W] tensor is a video clip. Wrap it as tv_tensors.Video so the v2
        # transforms (crops, flips, normalize, ...) apply with the SAME sampled parameters to
        # every frame (temporal consistency) instead of treating the frames as an independent
        # batch. Single images ([C, H, W] tensors or PIL) pass through unchanged.
        if isinstance(image, torch.Tensor) and image.ndim == 4:
            image = tv_tensors.Video(image)
        elif self.pil_input and isinstance(image, torch.Tensor) and image.ndim == 3 and image.dtype == torch.uint8:
            image = TF.to_pil_image(image)
        for transform in self.transforms:
            image = transform(image)
        return image
