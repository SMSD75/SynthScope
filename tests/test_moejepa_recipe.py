"""CPU checks of the MoE-JEPA training recipe on SID-Set (no network, no V-JEPA 2 download).

* [A] ``SIDSetDataset.prepare_split`` on a toy 2-shard parquet with the HF schema of ``saberzl/SID_Set``: the
  ``_sidset_{split}/<class>/NNNNN_RRRR.<ext>`` tree, extensions from the bytes, byte-identical files, ``.complete``;
  it returns early once complete, resumes a partial tree, raises on a row-count mismatch or stale files, and downloads
  the split when no shard is present,
* [B] ``SIDSetTrainDataset``: order (classes, then sorted names), labels = folder ids = class, ``max_images``, the HF
  ``datasets`` Image decoding (EXIF transpose) and RGB conversion,
* [C] ``moejepa_augment`` == the official ``augment_transform`` for the same torch seed (same PIL pixels),
* [D] ``SIDSetTrainDatasetModule``: transforms from the model config, PIL -> moejepa_augment -> vjepa2_processor ->
  ``[3, 256, 256]`` float (the processor stood in by a PIL -> tensor transform), the loaders' settings, prefetch,
* [E] ``AIGIMetrics`` ``multiclass_accuracy`` / ``class_accuracy`` == sklearn accuracy / per-class recall,
* [F] ``SynthScopeMoEJEPAModel.compute_loss`` (on a tiny random V-JEPA 2): ``train_3way`` -> CE of the three
  ``forward_3way`` logits, outputs [B, 3]; default -> the binary forward, outputs [B, 2],
* [G] the trainer's ``timm_cosine`` run with conf/trainer/image/moejepa.yaml: the lr of every optimizer step is HF
  ``get_cosine_schedule_with_warmup``'s of the previous step; ``val_accuracy`` = the real ``multiclass_accuracy``,
* [H] early stopping (patience 3, accuracy and loss), the earliest best epoch, resume keeps the count; [I] gradient
  clipping == the clipped-gradient update; [J] ``autocast_loss`` autocasts compute_loss; [K] select errors,
* [L] ``models.image.moejepa.export``: the official key filter, contiguous tensors, the release's metadata,
* [M] ``repro/official_evals/moejepa_sidset_eval.py`` ``--ckpt`` / ``--degrade`` (a stand-in model; tag, JSON fields).

Run: ``python tests/test_moejepa_recipe.py`` (plain asserts and a ``main()``, as the other tests; pytest, which the
SynthScope env does not have, would collect the ``test_*`` functions too).
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import huggingface_hub
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from accelerate import Accelerator
from accelerate.state import AcceleratorState
from omegaconf import OmegaConf
from PIL import Image
from safetensors import safe_open
from sklearn.metrics import accuracy_score, recall_score
from torch.utils.data import RandomSampler, SequentialSampler
from transformers import VJEPA2Config, VJEPA2Model, get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "interface"), str(ROOT / "benchmark")]

from dataset import SIDSetDataset, SIDSetTrainDataset, SIDSetTrainDatasetModule, SynthScopeModuleDict   # noqa: E402
from bench_eval import parse_degrade                                                                     # noqa: E402
from metrics import AIGIMetrics                                                                          # noqa: E402
from models.image.moejepa import export as moejepa_export                                                # noqa: E402
from models.image.moejepa import moejepa as moejepa_module                                               # noqa: E402
from models.image.moejepa.moejepa import SynthScopeMoEJEPAModel                                          # noqa: E402
from models.image.moejepa.preprocess import VJEPA2ImageTransform                                         # noqa: E402
from trainer import SynthScopeModelTrainer                                                               # noqa: E402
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
        # the tree is checked: missing dir -> hint; no/stale .complete (full run) -> error; smoke run needs no marker
        with raises(RuntimeError, "DatasetConfig.prefetch=true"):
            SIDSetTrainDataset(root, "validation", transform=None)
        with raises(RuntimeError, "DatasetConfig.prefetch=true"):
            SIDSetTrainDataset(root, "validation", transform=None, max_images=2)
        marker = root / "_sidset_train" / ".complete"
        good = marker.read_text()
        marker.unlink()
        with raises(RuntimeError, "DatasetConfig.prefetch=true"):
            SIDSetTrainDataset(root, "train", transform=None)
        assert len(SIDSetTrainDataset(root, "train", transform=lambda im: im, max_images=2)) == 6
        marker.write_text(json.dumps({c: 99 for c in CLASSES}))
        with raises(RuntimeError, "incomplete"):
            SIDSetTrainDataset(root, "train", transform=None)
        marker.write_text(good)
        assert len(SIDSetTrainDataset(root, "train", transform=lambda im: im)) == 9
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


# --- Task 2: metrics, model loss, trainer, export, evaluation -------------------------------------------------------

# A tiny randomly initialised V-JEPA 2 stands in for facebook/vjepa2-vitl-fpc64-256 (as tests/test_moejepa_smoke.py).
TINY_VJEPA2 = VJEPA2Config(hidden_size=64, num_hidden_layers=4, num_attention_heads=2, mlp_ratio=4.0, crop_size=32,
                           patch_size=16, frames_per_clip=4, tubelet_size=2, pred_hidden_size=32, pred_num_hidden_layers=1,
                           pred_num_attention_heads=2, pred_num_mask_tokens=2)


def tiny_moejepa(**model) -> SynthScopeMoEJEPAModel:
    cfg = OmegaConf.create({"ModelConfig": {"model_type": "moejepa", **model}})
    torch.manual_seed(0)
    with mock.patch.object(moejepa_module.AutoModel, "from_pretrained", lambda name: VJEPA2Model(TINY_VJEPA2)):
        return SynthScopeMoEJEPAModel(cfg)


def test_metrics() -> None:
    print("[E] multiclass_accuracy / class_accuracy == sklearn accuracy / per-class recall ...")
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 0, 2])
    preds = torch.tensor([0, 1, 1, 1, 2, 0, 0, 1])
    outputs = F.one_hot(preds, 3).float() * 3 + torch.randn(8, 3) * 0.1
    metrics = AIGIMetrics(["multiclass_accuracy", "class_accuracy"])
    metrics(outputs[:5], labels[:5], labels[:5])                # two batches: the values accumulate
    metrics(outputs[5:], labels[5:], labels[5:])
    got = {k: m.compute().item() for k, m in metrics.metrics_dict.items()}
    assert set(got) == {"multiclass_accuracy", "class_accuracy_0", "class_accuracy_1", "class_accuracy_2"}, got
    recall = recall_score(labels.numpy(), preds.numpy(), average=None)
    assert abs(got["multiclass_accuracy"] - accuracy_score(labels.numpy(), preds.numpy())) < 1e-6
    for c in range(3):
        assert abs(got[f"class_accuracy_{c}"] - recall[c]) < 1e-6, (c, got, recall)
    assert abs(got["multiclass_accuracy"] - 5 / 8) < 1e-6 and abs(got["class_accuracy_2"] - 1 / 3) < 1e-6
    metrics._reset_metrics_dict()
    metrics(outputs, labels, torch.zeros_like(labels))          # one folder: class_accuracy_0 = pooled accuracy
    assert abs(metrics.metrics_dict["class_accuracy_0"].compute().item() - 5 / 8) < 1e-6
    print(f"    pooled {got['multiclass_accuracy']:.3f}, per class "
          f"{[round(got[f'class_accuracy_{c}'], 3) for c in range(3)]} (= sklearn)")


def test_compute_loss() -> None:
    print("[F] compute_loss: train_3way -> CE of the 3 logits; default -> binary forward ...")
    images, labels = torch.randn(6, 3, 32, 32), torch.tensor([0, 1, 2, 2, 1, 0])
    three = tiny_moejepa(train_3way=True).eval()
    assert three.train_3way is True and tiny_moejepa().train_3way is False
    with torch.no_grad():
        out = three.compute_loss((images, labels, labels))
        logits = three.forward_3way(images)
    assert out["outputs"].shape == (6, 3) and torch.equal(out["outputs"], logits)
    assert torch.allclose(out["loss"], F.cross_entropy(logits, labels)), (out["loss"], F.cross_entropy(logits, labels))
    binary = tiny_moejepa(train_3way=False).eval()
    binary.load_state_dict(three.state_dict())
    with torch.no_grad():
        out2 = binary.compute_loss((images, labels.clamp(max=1), labels))
    assert out2["outputs"].shape == (6, 2) and torch.equal(out2["outputs"], binary(images))
    assert torch.allclose(out2["loss"], F.cross_entropy(binary(images), labels.clamp(max=1)))
    three.train()                                                # the loss trains the routers / routed experts
    three.compute_loss((images, labels, labels))["loss"].backward()
    grads = {n for n, p in three.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
    assert any(".mlp.router." in n for n in grads) and any(".mlp.routed_experts." in n for n in grads)
    assert not any(".mlp.shared_expert." in n for n in grads) and "fc.weight" in grads
    print(f"    3-way loss {out['loss'].item():.4f} = F.cross_entropy; binary outputs [6, 2]; grads reach routers / experts")


class ToyThreeWay(nn.Module):
    """A 3-way classifier with the model interface the trainer uses (``compute_loss``)."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(1)
        self.fc = nn.Linear(4, 3)

    def compute_loss(self, batch):
        x, y, _ = batch
        out = self.fc(x)
        return {"loss": F.cross_entropy(out, y), "outputs": out}


class ToyData:
    """11 training / 6 validation samples (all 3 classes), batch 4, drop_last=False: 3 optimizer steps per epoch (the last one short)."""

    def __init__(self):
        g = torch.Generator().manual_seed(0)
        x, y = torch.randn(17, 4, generator=g), torch.randint(0, 3, (17,), generator=g)
        y[11:] = torch.arange(6) % 3                     # every class in the validation set
        self.train, self.val = list(zip(x[:11], y[:11], y[:11])), list(zip(x[11:], y[11:], y[11:]))

    def train_dataloader(self):
        return torch.utils.data.DataLoader(self.train, batch_size=4, shuffle=True, drop_last=False)

    def val_dataloader(self):
        return torch.utils.data.DataLoader(self.val, batch_size=4, shuffle=False)

    def test_dataloader(self):
        return None


def recipe_trainer_config(save_path: str, **timm):
    cfg = OmegaConf.load(ROOT / "conf" / "trainer" / "image" / "moejepa.yaml")
    cfg.pop("defaults")
    cfg.save_path = save_path
    for key, value in timm.items():
        cfg.timm_cosine[key] = value
    return OmegaConf.create({"TrainerConfig": cfg, "metrics": ["multiclass_accuracy", "class_accuracy"],
                             "logger": {"type": None}})


def test_trainer_schedule() -> None:
    print("[G] trainer timm_cosine with conf/trainer/image/moejepa.yaml: lr per step = HF schedule one step late ...")
    with tempfile.TemporaryDirectory() as tmp, \
            mock.patch.object(SynthScopeModelTrainer, "_build_model", lambda self, config: ToyThreeWay()):
        # early stopping off here: the schedule over all 20 epochs (checked in [H])
        cfg = recipe_trainer_config(tmp, early_stop_patience=0)
        trainer = SynthScopeModelTrainer(cfg, ToyData())
        assert trainer.autocast_loss is True and trainer.optimizer.param_groups[0]["weight_decay"] == 0.05
        lrs, step = [], trainer.optimizer.step
        trainer.optimizer.step = lambda *a, **k: (lrs.append(trainer.optimizer.param_groups[0]["lr"]), step(*a, **k))[1]
        val_metrics, val = [], trainer.val
        trainer.val = lambda: (lambda r: (val_metrics.append(r[1]), r)[1])(val())
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            trainer.train()
        with open(f"{tmp}/val_losses.json") as f:
            record = json.load(f)
    n_iter, epochs = 3, 20
    total = n_iter * epochs
    assert int(0.1 * total) == 2 * n_iter                         # HF warmup = 10% of the steps = the 2 warmup epochs
    ref_opt = torch.optim.AdamW([nn.Parameter(torch.zeros(1))], lr=1e-5)
    hf = get_cosine_schedule_with_warmup(ref_opt, num_warmup_steps=int(0.1 * total), num_training_steps=total)
    want = []
    for _ in range(total):
        want.append(ref_opt.param_groups[0]["lr"])
        ref_opt.step()
        hf.step()
    assert len(lrs) == total, len(lrs)
    assert lrs[0] == 0.0 and want[0] == 0.0
    for t in range(1, total):
        assert abs(lrs[t] - want[t - 1]) <= 1e-12 + 1e-9 * want[t - 1], (t, lrs[t], want[t - 1])
    assert abs(max(lrs) - 1e-5) < 1e-15 and lrs.index(max(lrs)) == 2 * n_iter + 1   # peak one step after HF's
    accs = [m["multiclass_accuracy"] for m in val_metrics]
    assert record["val_accuracy"] == accs and len(accs) == epochs and record["best_epoch"] == accs.index(max(accs))
    assert all(set(m) == {"multiclass_accuracy", "class_accuracy_0", "class_accuracy_1", "class_accuracy_2"}
               for m in val_metrics), val_metrics[0]
    print(f"    {total} steps: lr(t) = HF lr(t - 1), peak 1e-5 at step {2 * n_iter + 1}, last {lrs[-1]:.2e}; "
          f"val_accuracy = multiclass_accuracy, best epoch {record['best_epoch']}")


class _Logger:
    def log_metrics(self, *args, **kwargs):
        pass

    def finish(self):
        pass


class _Interrupted(Exception):
    pass


def scripted_trainer(save_path: str, values, select="multiclass_accuracy", patience=3, start=0, stop_at=None,
                     epochs=None, save=True, clip=0.0, sgd_lr=0.1, accelerator=None):
    """A trainer (no __init__) on ToyThreeWay whose validation returns ``values[start:]`` in order (accuracy or loss);
    validation number ``stop_at`` raises ``_Interrupted`` (an interrupted job)."""
    cfg = OmegaConf.create({"TrainerConfig": {
        "epochs": epochs or len(values), "lr": sgd_lr, "save": save, "save_path": save_path,
        "timm_cosine": {"warmup_epochs": 0, "warmup_lr": 0.0, "min_lr": sgd_lr, "grad_accum_steps": 1,
                        "select": select, "early_stop_patience": patience, "max_grad_norm": clip, "log_every": 1000}},
        "metrics": ["multiclass_accuracy"]})
    trainer = SynthScopeModelTrainer.__new__(SynthScopeModelTrainer)
    trainer.config = cfg
    trainer.accelerator = accelerator or Accelerator(cpu=True)
    model = ToyThreeWay()
    optimizer = torch.optim.SGD(model.parameters(), lr=sgd_lr)
    data = ToyData()
    loader = torch.utils.data.DataLoader(data.train[:8], batch_size=4, shuffle=False)
    trainer.model, trainer.optimizer, trainer.train_loader = trainer.accelerator.prepare(model, optimizer, loader)
    trainer.global_step, trainer.logger, trainer.use_metrics = 0, _Logger(), False
    calls = iter(range(start, 10 ** 6))
    trainer.val_calls = 0

    def val():
        i = next(calls)
        if stop_at is not None and i == stop_at:
            raise _Interrupted()
        trainer.val_calls += 1
        if select == "loss":
            return values[i], {}
        return 1.0 - values[i], {"multiclass_accuracy": values[i]}

    trainer.val = val
    trainer.saved = []
    trainer._save_model = lambda tag, path: trainer.saved.append(str(tag))
    return trainer


def run_quiet(trainer) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):     # (stderr: progress bars)
        trainer._train_with_timm_cosine(trainer.config.TrainerConfig.timm_cosine)
    return out.getvalue()


def test_early_stopping_and_resume() -> None:
    print("[H] early stopping (patience 3), earliest best epoch, resume keeps the count ...")
    # Lightning EarlyStopping(mode="max", patience=3, min_delta=0): 0.7 at epoch 2 ties (no improvement), epochs 2-4
    # bring none -> stop after epoch 4; epochs 5-6 never run.
    accs = [0.5, 0.7, 0.7, 0.6, 0.65, 0.9, 0.95]
    f = SynthScopeModelTrainer._epochs_without_improvement
    assert f([], True) == 0 and f([0.5], True) == 0 and f([0.5, 0.5], True) == 1 and f(accs[:5], True) == 3
    assert f([None, 0.3], False) == 0 and f([0.3, None], False) == 1 and f([0.4, 0.4, 0.5], False) == 2
    with tempfile.TemporaryDirectory() as tmp:
        trainer = scripted_trainer(tmp, accs)
        log = run_quiet(trainer)
        assert trainer.val_calls == 5 and "Early stopping after epoch 4: 3 epochs without improvement" in log, log
        assert trainer.saved == ["last", "0", "best", "last", "1", "best", "last", "last", "last"], trainer.saved
        with open(f"{tmp}/val_losses.json") as fh:
            record = json.load(fh)
        assert record["val_accuracy"] == accs[:5] and record["best_epoch"] == 1, record
        assert trainer.global_step == 5 * 2
    with tempfile.TemporaryDirectory() as tmp:                    # select: loss, a strictly lower loss improves
        losses = [0.5, 0.4, 0.45, 0.4, 0.41, 0.3]
        trainer = scripted_trainer(tmp, losses, select="loss")
        log = run_quiet(trainer)
        assert trainer.val_calls == 5 and "Early stopping after epoch 4" in log, log
    with tempfile.TemporaryDirectory() as tmp:                    # no early stopping without the option
        trainer = scripted_trainer(tmp, accs, patience=0)
        assert "Early stopping" not in run_quiet(trainer) and trainer.val_calls == 7
    with tempfile.TemporaryDirectory() as tmp:                    # interrupted in epoch 3, then resumed twice
        first = scripted_trainer(tmp, accs, stop_at=3)
        try:
            run_quiet(first)
        except _Interrupted:
            pass
        else:
            raise AssertionError("the scripted interruption did not happen")
        with open(f"{tmp}/train_state/progress.json") as fh:
            assert json.load(fh)["epoch"] == 2
        second = scripted_trainer(tmp, accs, start=3)
        log = run_quiet(second)
        assert "Resuming after epoch 2" in log and second.val_calls == 2, (log, second.val_calls)
        assert "Early stopping after epoch 4: 3 epochs without improvement" in log, log
        with open(f"{tmp}/val_losses.json") as fh:
            record = json.load(fh)
        assert record["val_accuracy"] == accs[:5] and record["best_epoch"] == 1, record
        third = scripted_trainer(tmp, accs, start=5)              # a rerun after the stop trains nothing
        log = run_quiet(third)
        assert third.val_calls == 0 and "already stopped after epoch 4" in log, log
    print("    stops after epoch 4 (val acc and val loss), best epoch 1 (the earlier of a tie); "
          "resumed run stops at the same epoch; a rerun after the stop trains nothing")


def test_gradient_clipping() -> None:
    print("[I] max_grad_norm: the update equals the clipped-gradient update ...")
    lr, max_norm = 0.1, 0.05
    with tempfile.TemporaryDirectory() as tmp:
        trainer = scripted_trainer(tmp, [0.5], save=False, clip=max_norm, sgd_lr=lr)
        trainer.train_loader = trainer.accelerator.prepare(
            torch.utils.data.DataLoader(ToyData().train[:4], batch_size=4, shuffle=False))
        model = trainer.accelerator.unwrap_model(trainer.model)
        ref = ToyThreeWay()
        ref.load_state_dict(model.state_dict())
        x, y, f = (torch.stack(v) for v in zip(*ToyData().train[:4]))
        ref.compute_loss((x, y, f))["loss"].backward()
        norm = torch.nn.utils.clip_grad_norm_(ref.parameters(), max_norm)
        assert norm > 4 * max_norm, norm                              # the clipping is active
        want = {n: p.detach() - lr * p.grad for n, p in ref.named_parameters()}
        run_quiet(trainer)
        for n, p in model.named_parameters():
            assert torch.allclose(p.detach(), want[n], atol=1e-7), (n, p, want[n])
    with tempfile.TemporaryDirectory() as tmp:                        # without the option: the unclipped update
        trainer = scripted_trainer(tmp, [0.5], save=False, clip=0.0, sgd_lr=lr)
        trainer.train_loader = trainer.accelerator.prepare(
            torch.utils.data.DataLoader(ToyData().train[:4], batch_size=4, shuffle=False))
        model = trainer.accelerator.unwrap_model(trainer.model)
        start = {n: p.detach().clone() for n, p in model.named_parameters()}
        run_quiet(trainer)
        moved = sum((p.detach() - start[n]).pow(2).sum() for n, p in model.named_parameters()).sqrt()
        assert abs(moved - lr * norm) < 1e-6, (moved, lr * norm)
    print(f"    grad norm {norm:.3f} -> clipped to {max_norm}: parameters = p - lr x clipped grad")


class ToyHead(nn.Module):
    """compute_loss through a method that is not forward (as MoE-JEPA's forward_3way), so accelerate's forward-only
    autocast does not reach it."""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 3)

    def head(self, x):
        return self.fc(x)

    def compute_loss(self, batch):
        out = self.head(batch[0])
        return {"loss": F.cross_entropy(out.float(), batch[1]), "outputs": out}


def test_autocast_loss() -> None:
    print("[J] autocast_loss: compute_loss runs under the accelerator's bf16 autocast ...")
    AcceleratorState._reset_state(True)
    try:
        accelerator = Accelerator(cpu=True, mixed_precision="bf16")
        trainer = SynthScopeModelTrainer.__new__(SynthScopeModelTrainer)
        trainer.accelerator, trainer.model = accelerator, accelerator.prepare(ToyHead())
        batch = (torch.randn(2, 4), torch.tensor([0, 2]), torch.tensor([0, 2]))
        assert trainer._compute_loss(batch)["outputs"].dtype == torch.float32        # no flag: fp32 outside forward
        trainer.autocast_loss = True
        assert trainer._compute_loss(batch)["outputs"].dtype == torch.bfloat16
    finally:
        AcceleratorState._reset_state(True)
    print("    without the flag fp32 (accelerate autocasts forward only), with it bf16")


def test_select_errors() -> None:
    print("[K] select: multiclass_accuracy needs the metric; unknown select values are rejected ...")
    with tempfile.TemporaryDirectory() as tmp:
        trainer = scripted_trainer(tmp, [0.5])
        trainer.config.metrics = ["real_accuracy", "fake_accuracy"]
        with raises(ValueError, "needs metrics to contain multiclass_accuracy"):
            run_quiet(trainer)
        trainer = scripted_trainer(tmp, [0.5], select="multiclass_acc")
        with raises(ValueError, "expected loss, accuracy or multiclass_accuracy"):
            run_quiet(trainer)
    print("    clear ValueErrors")


def test_export() -> None:
    print("[L] export: the official key filter, contiguous tensors, the release's metadata ...")
    with tempfile.TemporaryDirectory() as tmp:
        fake = {"model.embeddings.patch.weight": torch.zeros(2, 2),
                "model.encoder.layer.21.mlp.shared_expert.fc1.weight": torch.zeros(2),
                "model.encoder.layer.21.mlp.router.weight": torch.ones(3, 2).t(),        # non-contiguous
                "model.encoder.layer.21.mlp.routed_experts.0.fc1.weight": torch.ones(2),
                "model.encoder.layer.20.mlp.fc1.weight": torch.zeros(2),
                "pooler.w.weight": torch.ones(1, 2), "noise_stream.cnn.1.num_batches_tracked": torch.tensor(5),
                "fc.weight": torch.ones(3, 2)}
        assert not fake["model.encoder.layer.21.mlp.router.weight"].is_contiguous()
        torch.save(fake, f"{tmp}/model_best.pth")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            moejepa_export.main(["--ckpt", f"{tmp}/model_best.pth", "--out", f"{tmp}/a.safetensors",
                                 "--epoch", "14", "--global-step", "98445"])
        assert "Saved 5 tensors" in out.getvalue(), out.getvalue()
        with safe_open(f"{tmp}/a.safetensors", "pt") as fh:
            keys, meta = set(fh.keys()), fh.metadata()
            assert torch.equal(fh.get_tensor("model.encoder.layer.21.mlp.router.weight"), torch.ones(2, 3))
        assert keys == {"model.encoder.layer.21.mlp.router.weight", "model.encoder.layer.21.mlp.routed_experts.0.fc1.weight",
                        "pooler.w.weight", "noise_stream.cnn.1.num_batches_tracked", "fc.weight"}, keys
        assert meta["epoch"] == "14" and meta["global_step"] == "98445"
        release = ('{"num_experts": 6, "lr": 1e-05, "aux_loss_weight": 0.1, "router_temperature": 0.5, '
                   '"weight_decay": 0.05, "train_last_n_layers": 3, "lambda_energy": 0.9, "unfreeze_last_n_blocks": 0, '
                   '"pooling_strategy": "mil", "top_k": 2, "do_noise_stream": true, "out_classes": 3}')
        assert meta["hyper_parameters"] == release, meta
        moejepa_export.export(fake, f"{tmp}/b.safetensors")              # without --epoch / --global-step
        with safe_open(f"{tmp}/b.safetensors", "pt") as fh:
            assert set(fh.metadata()) == {"hyper_parameters"}
        with raises(ValueError, "not a MoE-JEPA state dict"):
            moejepa_export.export({"fc.weight": torch.ones(1)}, f"{tmp}/c.safetensors")
        # a real (tiny) model: the export keeps exactly the tensors the engine does not rebuild (pretrained_prefixes)
        model = tiny_moejepa(train_3way=True)
        sd = model.state_dict()
        exported = moejepa_export.export(sd, f"{tmp}/tiny.safetensors")
        assert set(exported) == {k for k in sd if not k.startswith(model.pretrained_prefixes)}
        fresh = tiny_moejepa()
        missing, unexpected = fresh.load_state_dict(exported, strict=False)
        assert not unexpected and all(k.startswith(fresh.pretrained_prefixes) for k in missing)
    print(f"    kept 5 of 8 fake keys, metadata = the release's; tiny model: {len(exported)} of {len(sd)} tensors, "
          "the rest = pretrained_prefixes")


def load_eval_script():
    spec = importlib.util.spec_from_file_location("moejepa_sidset_eval", ROOT / "repro" / "official_evals" / "moejepa_sidset_eval.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _StandInThreeWay(nn.Module):
    """Predicts the class from the image's mean red value (the test images encode their class there)."""

    def forward_3way(self, x):
        return F.one_hot((x[:, 0].mean((1, 2)) * 3).long().clamp(0, 2), 3).float()


def test_eval_script() -> None:
    print("[M] moejepa_sidset_eval.py --ckpt / --degrade (stand-in model) ...")
    script = load_eval_script()
    seen = []

    def transform(image):
        seen.append(np.asarray(image).copy())
        return TF.to_tensor(image)

    det = SimpleNamespace(_engine=SimpleNamespace(device="cpu", _get_model=lambda spec: _StandInThreeWay()),
                          spec=SimpleNamespace(transform=transform))
    loads = []
    with tempfile.TemporaryDirectory() as tmp:
        root, repro = Path(tmp) / "SIDSet", Path(tmp) / "repro"
        (repro / "bench_results").mkdir(parents=True)
        originals = {}
        for label, c in enumerate(CLASSES):
            (root / "_sidset_test" / c).mkdir(parents=True)
            arr = np.full((24, 32, 3), 40, np.uint8)
            arr[..., 0] = int((label + 0.5) / 3 * 255)
            Image.fromarray(arr).save(root / "_sidset_test" / c / "a.png")
            originals[c] = Image.fromarray(arr)
        with mock.patch.object(script, "REPRO", repro), \
                mock.patch.object(script.synthscope, "load", lambda name, **kw: (loads.append((name, kw)), det)[1]), \
                contextlib.redirect_stdout(io.StringIO()):
            script.main(["--root", str(root), "--ckpt", f"{tmp}/model_best.pth", "--degrade", "jpeg50", "--workers", "0"])
        assert loads == [("moejepa", {"checkpoint": f"{tmp}/model_best.pth"})], loads
        result = json.loads((repro / "bench_results" / "moejepa_sidset_3way_model_best_jpeg50.json").read_text())
        assert result["tag"] == "moejepa_sidset_3way_model_best_jpeg50" and result["degrade"] == "jpeg50"
        assert result["ckpt"] == str(Path(f"{tmp}/model_best.pth").resolve())
        assert result["bf16"]["total"]["acc"] == 100.0 and result["fp32"]["total"]["acc"] == 100.0, result
        want = [np.asarray(parse_degrade("jpeg50")(originals[c])) for c in CLASSES]
        assert len(seen) == 3 and all(np.array_equal(a, b) for a, b in zip(seen, want))
        line = json.loads((repro / "MASTER_RESULTS.jsonl").read_text().splitlines()[-1])
        assert line["ckpt"] == result["ckpt"] and line["degrade"] == "jpeg50"
        seen.clear()                                              # the default: the registry's checkpoint, no degradation
        with mock.patch.object(script, "REPRO", repro), mock.patch.object(script, "get_engine", lambda: det._engine), \
                mock.patch.object(script, "get_spec", lambda key: det.spec), \
                mock.patch.object(script.synthscope, "load", lambda *a, **kw: loads.append(a)), \
                contextlib.redirect_stdout(io.StringIO()):
            script.main(["--root", str(root), "--workers", "0"])
        assert len(loads) == 1
        result = json.loads((repro / "bench_results" / "moejepa_sidset_3way.json").read_text())
        assert result["ckpt"] == "official moejepa_sidset.safetensors" and result["degrade"] is None
        assert all(np.array_equal(a, np.asarray(originals[c])) for a, c in zip(seen, CLASSES))
        assert "degrade" not in json.loads((repro / "MASTER_RESULTS.jsonl").read_text().splitlines()[-1])
    print("    synthscope.load('moejepa', checkpoint=...), images degraded before the transform, "
          "tag _model_best_jpeg50, ckpt / degrade in the JSON; default: registry checkpoint, tag moejepa_sidset_3way, "
          "images unchanged")


def main() -> None:
    test_prepare_split_layout()
    test_prepare_split_idempotent_and_resumes()
    test_prepare_split_wrong_row_count_raises()
    test_prepare_split_downloads_missing_shards()
    test_train_dataset_items()
    test_moejepa_augment_matches_official()
    test_module()
    test_metrics()
    test_compute_loss()
    test_trainer_schedule()
    test_early_stopping_and_resume()
    test_gradient_clipping()
    test_autocast_loss()
    test_select_errors()
    test_export()
    test_eval_script()
    print("ALL MOE-JEPA RECIPE CHECKS PASSED")


if __name__ == "__main__":
    main()
