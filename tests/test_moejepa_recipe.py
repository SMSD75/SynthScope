"""CPU checks of the MoE-JEPA training recipe on SID-Set (no network, no V-JEPA 2 download).

* [A] ``SIDSetDataset.prepare_split`` on a toy 2-shard parquet with the HF schema of ``saberzl/SID_Set``: the
  ``_sidset_{split}/<class>/NNNNN_RRRR.<ext>`` tree, extensions from the bytes, byte-identical files, ``.complete``;
  it returns early once complete, resumes a partial tree, raises on a row-count mismatch or stale files, and downloads
  the split when no shard is present,
* [B] ``SIDSetTrainDataset``: order (classes, then sorted names), labels = folder ids = class, ``max_images``, the HF
  ``datasets`` Image decoding (EXIF transpose) and RGB conversion,
* [C] ``moejepa_augment`` == the official ``augment_transform`` for the same torch seed (same PIL pixels),
* [D] ``SIDSetTrainDatasetModule``: transforms from the model config, PIL -> moejepa_augment -> vjepa2_processor ->
  ``[3, 256, 256]`` float (the processor stood in by a PIL -> tensor transform), the loaders' settings, prefetch.

Run: ``python tests/test_moejepa_recipe.py`` (plain asserts and a ``main()``, as the other tests; pytest, which the
SynthScope env does not have, would collect the ``test_*`` functions too).
"""
from __future__ import annotations

import contextlib
import io
import json
import re
import sys
import tempfile
from pathlib import Path
from unittest import mock

import huggingface_hub
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from omegaconf import OmegaConf
from PIL import Image
from torch.utils.data import RandomSampler, SequentialSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from dataset import SIDSetDataset, SIDSetTrainDataset, SIDSetTrainDatasetModule, SynthScopeModuleDict   # noqa: E402
from models.image.moejepa.preprocess import VJEPA2ImageTransform                                         # noqa: E402
from transformations import AIGITransformations                                                          # noqa: E402

try:                                    # HF datasets (not a SynthScope dependency): the official decoding, for [B]
    from datasets.features.image import Image as HFImage
except ImportError:
    HFImage = None

CLASSES = SIDSetDataset.classes
SCHEMA = pa.schema([
    ("img_id", pa.string()),
    ("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
    ("mask", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
    ("width", pa.int64()),
    ("height", pa.int64()),
    ("label", pa.int64()),
])
# The official augment_transform (MoE-JEPA train/train.py), verbatim.
OFFICIAL_AUGMENT = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
    T.RandomRotation(degrees=15),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
])


class StubVJEPA2Processor:
    """Stands in for ``AutoVideoProcessor`` (same call and output layout): PIL -> ``[1, 1, 3, 256, 256]``."""

    def __call__(self, img, return_tensors="pt"):
        return {"pixel_values_videos": TF.to_tensor(img.resize((256, 256)))[None, None]}


def encode(kind: str, seed: int, size=(40, 30)) -> bytes:
    """Random image bytes: ``jpeg``, ``jpeg_exif`` (Orientation 6), ``png`` (RGB), ``png_l`` (grayscale), ``png_rgba``."""
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, (size[1], size[0], 4), dtype=np.uint8)
    buf = io.BytesIO()
    if kind == "png_l":
        Image.fromarray(arr[..., 0], "L").save(buf, "PNG")
    elif kind == "png_rgba":
        Image.fromarray(arr, "RGBA").save(buf, "PNG")
    elif kind == "png":
        Image.fromarray(arr[..., :3], "RGB").save(buf, "PNG")
    else:
        im = Image.fromarray(arr[..., :3], "RGB")
        exif = Image.Exif()
        if kind == "jpeg_exif":
            exif[0x0112] = 6
        im.save(buf, "JPEG", quality=90, exif=exif)
    return buf.getvalue()


# Two shards of the split; each row: (kind, label). Row groups of 2 rows.
SHARDS = [
    [("jpeg", 0), ("png", 1), ("jpeg", 2), ("png_l", 0), ("jpeg_exif", 1)],
    [("png_rgba", 2), ("jpeg", 1), ("png", 0), ("jpeg", 2)],
]


def write_split(root: Path, split: str, shards=SHARDS) -> dict[str, bytes]:
    """The toy parquet shards of ``split`` in the HF snapshot layout; returns {relative output path: bytes}."""
    data = root / "_downloads_trainval" / "data"
    data.mkdir(parents=True, exist_ok=True)
    expected = {}
    for s, rows in enumerate(shards):
        images = [encode(kind, 100 * s + r) for r, (kind, _) in enumerate(rows)]
        table = pa.table({
            "img_id": [f"{split}_{s}_{r}" for r in range(len(rows))],
            "image": [{"bytes": b, "path": None} for b in images],
            "mask": [{"bytes": None, "path": None} for _ in rows],
            "width": [40] * len(rows),
            "height": [30] * len(rows),
            "label": [label for _, label in rows],
        }, schema=SCHEMA)
        pq.write_table(table, data / f"{split}-{s:05d}-of-{len(shards):05d}.parquet", row_group_size=2)
        for r, ((kind, label), b) in enumerate(zip(rows, images)):
            ext = "png" if kind.startswith("png") else "jpg"
            expected[f"{CLASSES[label]}/{s:05d}_{r:04d}.{ext}"] = b
    return expected


def tree(dest: Path) -> dict[str, bytes]:
    return {f"{c}/{p.name}": p.read_bytes() for c in CLASSES for p in sorted((dest / c).iterdir())}


@contextlib.contextmanager
def raises(exc: type[Exception], match: str = ""):
    try:
        yield
    except exc as e:
        assert re.search(match, str(e)), (match, str(e))
    else:
        raise AssertionError(f"{exc.__name__} was not raised")


def _no_download(*args, **kwargs):
    raise AssertionError("snapshot_download must not be called when the shards are present")


def no_download():
    """Patch ``huggingface_hub.snapshot_download`` (prepare_split imports it at call time) to fail if called."""
    return mock.patch.object(huggingface_hub, "snapshot_download", _no_download)


def test_prepare_split_layout() -> None:
    print("[A] prepare_split lays out the parquet split as an image tree ...")
    with tempfile.TemporaryDirectory() as tmp, no_download():
        root = Path(tmp)
        expected = write_split(root, "train")
        SIDSetDataset.prepare_split(root, "train")
        dest = root / "_sidset_train"
        assert tree(dest) == expected                   # names, extensions, classes, bytes verbatim
        counts = json.loads((dest / ".complete").read_text())
        assert counts == {"real": 3, "full_synthetic": 3, "tampered": 3}, counts
        assert not (root / "_sidset_validation").exists()
    print(f"    2 shards, {len(expected)} files (JPEG + PNG, 3 classes) byte-identical, .complete {counts}")


def test_prepare_split_idempotent_and_resumes() -> None:
    print("[A] prepare_split returns early when complete and resumes a partial tree ...")
    with tempfile.TemporaryDirectory() as tmp, no_download():
        root = Path(tmp)
        expected = write_split(root, "validation")
        SIDSetDataset.prepare_split(root, "validation")
        dest = root / "_sidset_validation"
        kept = dest / "real" / "00000_0000.jpg"
        kept_mtime = kept.stat().st_mtime_ns
        removed = dest / "tampered" / "00001_0003.jpg"
        removed.unlink()
        SIDSetDataset.prepare_split(root, "validation")   # .complete present: nothing is checked or written
        assert not removed.exists()
        # a partial tree (no .complete, a missing file, the temp file of an interrupted write) is completed
        (dest / ".complete").unlink()
        (dest / "full_synthetic" / "00000_0001.png").unlink()
        (dest / "full_synthetic" / "00000_0001.png.tmp").write_bytes(b"partial")
        SIDSetDataset.prepare_split(root, "validation")
        assert tree(dest) == expected
        assert kept.stat().st_mtime_ns == kept_mtime     # existing files are kept, not rewritten
        assert (dest / ".complete").exists()
        # force re-checks a complete tree and restores a missing file
        removed.unlink()
        SIDSetDataset.prepare_split(root, "validation", force=True)
        assert tree(dest) == expected
    print("    early return on .complete; resume restores missing files and replaces temp files; force re-checks")


def test_prepare_split_wrong_row_count_raises() -> None:
    print("[A] a row-count mismatch or stale files raise ...")
    original = pq.ParquetFile.read_row_group

    def drop_last_row(self, i, *args, **kwargs):
        table = original(self, i, *args, **kwargs)
        return table.slice(0, table.num_rows - 1) if i == 0 else table

    with tempfile.TemporaryDirectory() as tmp, no_download():
        root = Path(tmp)
        write_split(root, "train")
        with mock.patch.object(pq.ParquetFile, "read_row_group", drop_last_row), raises(RuntimeError, "parquet rows"):
            SIDSetDataset.prepare_split(root, "train")
        assert not (root / "_sidset_train" / ".complete").exists()
        (root / "_sidset_train" / "real" / "99999_0000.jpg").write_bytes(b"stale")
        with raises(RuntimeError, "stale"):
            SIDSetDataset.prepare_split(root, "train")
        assert not (root / "_sidset_train" / ".complete").exists()
    print("    rows read != metadata.num_rows -> RuntimeError; an extra file in the tree -> RuntimeError")


def test_prepare_split_downloads_missing_shards() -> None:
    print("[A] prepare_split downloads the split's shards when none is present ...")
    calls = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        def fake_download(repo_id, **kwargs):
            calls.append((repo_id, kwargs))
            write_split(root, "train")

        with mock.patch.object(huggingface_hub, "snapshot_download", fake_download):
            SIDSetDataset.prepare_split(root, "train")
        assert calls == [("saberzl/SID_Set", {"repo_type": "dataset", "local_dir": str(root / "_downloads_trainval"),
                                              "allow_patterns": ["data/train-*"]})], calls
        assert (root / "_sidset_train" / ".complete").exists()
        with raises(ValueError, "no 'val' split"):
            SIDSetDataset.prepare_split(root, "val")
    print(f"    snapshot_download{calls[0][1]}")


def test_train_dataset_items() -> None:
    print("[B] SIDSetTrainDataset: order, labels, max_images, HF decoding ...")
    with tempfile.TemporaryDirectory() as tmp, no_download():
        root = Path(tmp)
        expected = write_split(root, "train")
        SIDSetDataset.prepare_split(root, "train")
        ds = SIDSetTrainDataset(root, "train", transform=lambda im: im)
        order = [k for c in CLASSES for k in sorted(k for k in expected if k.startswith(c + "/"))]
        assert [f"{CLASSES[label]}/{p.name}" for p, label in ds.samples] == order
        assert [label for _, label in ds.samples] == [0, 0, 0, 1, 1, 1, 2, 2, 2]
        for i, (path, label) in enumerate(ds.samples):
            image, y, folder = ds[i]
            assert y.dtype == torch.long and int(y) == label and int(folder) == label
            assert isinstance(image, Image.Image) and image.mode == "RGB", (path.name, image.mode)
            if HFImage is not None:
                # the official pipeline: HF datasets decodes the bytes, prepare_sidset converts non-RGB to RGB
                official = HFImage().decode_example({"bytes": expected[f"{CLASSES[label]}/{path.name}"], "path": None})
                official = official if official.mode == "RGB" else official.convert("RGB")
                assert np.array_equal(np.asarray(image), np.asarray(official)), path.name
        exif = ds[[p.name for p, _ in ds.samples].index("00000_0004.jpg")][0]
        assert exif.size == (30, 40), exif.size         # Orientation 6: transposed, as the HF decoding
        small = SIDSetTrainDataset(root, "train", transform=lambda im: im, max_images=2)
        first_two = [k for c in CLASSES for k in [o for o in order if o.startswith(c + "/")][:2]]
        assert [f"{CLASSES[label]}/{p.name}" for p, label in small.samples] == first_two
        with raises(ValueError):
            SIDSetTrainDataset(root, "test", transform=None)
    hf = "== HF datasets decoding" if HFImage is not None else "(HF datasets not installed: decoding parity skipped)"
    print(f"    {len(ds)} items in class / name order, labels = folder ids, max_images=2 -> {len(small)}; pixels {hf}")


def test_moejepa_augment_matches_official() -> None:
    print("[C] moejepa_augment == official augment_transform for the same torch seed ...")
    aug = AIGITransformations(["moejepa_augment"])
    rng = np.random.default_rng(0)
    for seed in range(20):
        image = Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8), "RGB")
        torch.manual_seed(seed)
        want = OFFICIAL_AUGMENT(image)
        torch.manual_seed(seed)
        got = aug(image)
        assert isinstance(got, Image.Image) and got.size == image.size
        assert np.array_equal(np.asarray(got), np.asarray(want)), seed
    assert repr(aug.transforms[0]) == repr(OFFICIAL_AUGMENT)
    print("    20 seeds: identical PIL pixels")


def module_config(root: Path, **dataset) -> OmegaConf:
    names = ["moejepa_augment", "vjepa2_processor"]
    return OmegaConf.create({
        "ModelConfig": {"model_type": "moejepa", "eval_transform_list": ["vjepa2_processor"],
                        "train_transform_list": names, "val_transform_list": names},
        "DatasetConfig": {"name": "sidset_train", "root_dir": str(root), "train_batch_size": 4, "val_batch_size": 3,
                          "num_workers": 0, "prefetch": True, "max_images": None, **dataset},
        "TrainerConfig": {},
    })


def stub_processor(module) -> None:
    """Give the module's ``vjepa2_processor`` steps the stand-in processor (no HF download)."""
    for transform in (module.train_transform, module.val_transform):
        assert transform.transform_list == ["moejepa_augment", "vjepa2_processor"], transform
        assert isinstance(transform.transforms[1], VJEPA2ImageTransform)
        transform.transforms[1]._processor = StubVJEPA2Processor()


def test_module() -> None:
    print("[D] SIDSetTrainDatasetModule: transforms, loaders, batches ...")
    with tempfile.TemporaryDirectory() as tmp, no_download():
        root = Path(tmp)
        write_split(root, "train")
        write_split(root, "validation", SHARDS[:1])
        assert SynthScopeModuleDict["sidset_train"] is SIDSetTrainDatasetModule
        module = SIDSetTrainDatasetModule(module_config(root))      # prefetch: lays out both splits
        assert (root / "_sidset_train" / ".complete").exists() and (root / "_sidset_validation" / ".complete").exists()
        assert len(module.train_dataset) == 9 and len(module.val_dataset) == 5
        stub_processor(module)
        torch.manual_seed(0)
        x = module.train_transform(Image.open(root / "_sidset_train" / "real" / "00000_0000.jpg").convert("RGB"))
        assert x.shape == (3, 256, 256) and x.dtype == torch.float32
        train, val = module.train_dataloader(), module.val_dataloader()
        assert module.test_dataloader() is None
        assert isinstance(train.sampler, RandomSampler) and isinstance(val.sampler, SequentialSampler)
        assert train.batch_sampler.batch_size == 4 and val.batch_sampler.batch_size == 3
        assert train.drop_last is False and val.drop_last is False and train.pin_memory and val.pin_memory
        assert len(train) == 3 and len(val) == 2                    # drop_last=False: 9 / 4 -> 3, 5 / 3 -> 2
        labels = []
        for images, y, folder in val:
            assert images.shape[1:] == (3, 256, 256) and images.dtype == torch.float32
            assert y.dtype == torch.long and torch.equal(y, folder)
            labels += y.tolist()
        assert labels == [0, 0, 1, 1, 2], labels
        images, y, folder = next(iter(train))
        assert images.shape == (4, 3, 256, 256) and torch.equal(y, folder)
        # workers: persistent, prefetch_factor 2 (not iterated)
        workers = SIDSetTrainDatasetModule(module_config(root, num_workers=2, max_images=1))
        assert len(workers.train_dataset) == 3 and len(workers.val_dataset) == 3
        for loader in (workers.train_dataloader(), workers.val_dataloader()):
            assert loader.num_workers == 2 and loader.persistent_workers and loader.prefetch_factor == 2
    print("    PIL -> moejepa_augment -> vjepa2_processor (stand-in) -> [3, 256, 256] float; batches (x, y, y); "
          "shuffle / drop_last=False / workers settings")


def main() -> None:
    test_prepare_split_layout()
    test_prepare_split_idempotent_and_resumes()
    test_prepare_split_wrong_row_count_raises()
    test_prepare_split_downloads_missing_shards()
    test_train_dataset_items()
    test_moejepa_augment_matches_official()
    test_module()
    print("ALL MOE-JEPA RECIPE CHECKS PASSED")


if __name__ == "__main__":
    main()
