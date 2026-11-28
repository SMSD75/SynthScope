"""Score a benchmark with the OFFICIAL NS-Net code (HorizonTEL/NS-Net @ 930c8aa), as test.py / validate.py do, on the
same file lists and batch order as SynthScope's bench_eval (reals then fakes, sorted, batches of --bs).

Captions: BLIP base (image_to_text.py: BlipProcessor + generate + decode(skip_special_tokens)), with the PIL image
processor (transformers 5 BlipImageProcessorPil == the 4.x slow default) or, with --blip-proc tv, the torchvision one.
Patch shuffle: --seed-mode crc32 seeds Python's random with the crc32 of the image's RGB bytes before the official
PatchSelectionTransform (the per-image draw SynthScope uses); --seed-mode global keeps the official unseeded draw.
"""
import argparse
import json
import os
import random
import sys
import time
import zlib
from pathlib import Path

import pkg_resources
import packaging
import packaging.version

pkg_resources.packaging = packaging          # official clip.py imports packaging from pkg_resources
# A clone of the official repo (github.com/HorizonTEL/NS-Net, checked out at 930c8aa): set NSNET_OFFICIAL_REPO to its path.
REF = os.environ.get("NSNET_OFFICIAL_REPO", "./NS-Net")
sys.path.insert(0, REF)

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from sklearn.metrics import accuracy_score, average_precision_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, BlipForConditionalGeneration, BlipImageProcessor, BlipImageProcessorPil

from data.PatchSelectionTransform import PatchSelectionTransform
from models.clip_models import CLIPModel
from options.test_options import TestOptions


# bench_eval's file discovery (benchmark/bench_eval.py @ 1b607c1: _images, _collect, discover for "ufd" / "pergen"),
# copied because the official repo's ``models`` package shadows SynthScope's.
IMAGE_EXTS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".bmp", ".tif", ".tiff", ".JPEG"}
REAL_DIRNAMES = ("0_real", "real", "reals")
FAKE_DIRNAMES = ("1_fake", "fake", "fakes", "ai")
SHARED_REAL_DIRS = {"imagenet", "laion", "_real_pool", "real", "0_real", "reals"}
UFD_REAL = {"guided": "imagenet"}


def _collect(gen_dir, dirnames):
    out = []
    for name in dirnames:
        for sub in gen_dir.rglob(name):
            if sub.is_dir():
                out += [p for p in sub.rglob("*") if p.suffix.lower() in {e.lower() for e in IMAGE_EXTS}]
    seen, uniq = set(), []
    for p in out:
        if p not in seen:
            seen.add(p); uniq.append(p)
    return sorted(uniq)


def discover(benchmark, root, shared_reals, select):
    out = []
    if benchmark == "ufd":
        for gen in sorted(p.name for p in root.iterdir() if p.is_dir() and p.name not in SHARED_REAL_DIRS):
            if select and gen not in select:
                continue
            reals, fakes = _collect(root / UFD_REAL.get(gen, "laion"), REAL_DIRNAMES), _collect(root / gen, FAKE_DIRNAMES)
            if reals and fakes:
                out.append((gen, reals, fakes))
        return out
    for gen_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        if gen_dir.name in SHARED_REAL_DIRS and gen_dir.name != root.name:
            continue
        if select and gen_dir.name not in select:
            continue
        reals, fakes = _collect(gen_dir, REAL_DIRNAMES), _collect(gen_dir, FAKE_DIRNAMES)
        if reals and fakes:
            out.append((gen_dir.name, reals, fakes))
    return out


class Images(Dataset):
    def __init__(self, paths, seed_mode, blip_proc):
        self.paths, self.seed_mode, self.blip_proc = paths, seed_mode, blip_proc
        self.tf = T.Compose([PatchSelectionTransform(patch_size=32, num_patches=49), T.ToTensor(),
                             T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = Image.open(self.paths[i]).convert("RGB")
        if self.seed_mode == "crc32":
            random.seed(zlib.crc32(np.ascontiguousarray(np.array(image)).tobytes()))
        x = self.tf(image)
        pv = self.blip_proc(image, return_tensors="pt")["pixel_values"][0]
        return x, pv, i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--benchmark", default="pergen")
    ap.add_argument("--select", default=None)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--blip", required=True)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--seed-mode", default="crc32", choices=["crc32", "global"])
    ap.add_argument("--blip-proc", default="pil", choices=["pil", "tv"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    sys.argv = [sys.argv[0]]
    opt = TestOptions().parse(print_options=False)
    model = CLIPModel(opt)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"), strict=True)
    model.cuda().eval()
    blip = BlipForConditionalGeneration.from_pretrained(args.blip).cuda().eval()
    tok = AutoTokenizer.from_pretrained(args.blip)
    proc = (BlipImageProcessorPil if args.blip_proc == "pil" else BlipImageProcessor).from_pretrained(args.blip)

    select = set(args.select.split(",")) if args.select else None
    gens = discover(args.benchmark, Path(args.data), None, select)
    out = {"protocol": vars(args), "generators": {}, "per_image": []}
    for name, reals, fakes in gens:
        if args.limit:
            reals, fakes = reals[:args.limit], fakes[:args.limit]
        paths = reals + fakes
        labels = np.array([0] * len(reals) + [1] * len(fakes))
        t0 = time.time()
        probs = np.zeros(len(paths))
        caps = [None] * len(paths)
        loader = DataLoader(Images(paths, args.seed_mode, proc), batch_size=args.bs, shuffle=False,
                            num_workers=args.workers)
        with torch.no_grad():
            for x, pv, idx in loader:
                gen = blip.generate(pixel_values=pv.cuda())
                c = [tok.decode(o, skip_special_tokens=True) for o in gen]
                p = model(x.cuda(), c)["label"].sigmoid().flatten().cpu().numpy()
                probs[idx.numpy()] = p
                for j, cap in zip(idx.tolist(), c):
                    caps[j] = cap
        r = {"n_real": len(reals), "n_fake": len(fakes),
             "acc": accuracy_score(labels, probs > 0.5) * 100,
             "ap": average_precision_score(labels, probs) * 100,
             "r_acc": accuracy_score(labels[labels == 0], probs[labels == 0] > 0.5) * 100,
             "f_acc": accuracy_score(labels[labels == 1], probs[labels == 1] > 0.5) * 100}
        out["generators"][name] = r
        out["per_image"] += [{"generator": name, "path": str(pth), "label": int(y), "prob": float(pr), "caption": cp}
                             for pth, y, pr, cp in zip(paths, labels, probs, caps)]
        print(f"  {name:28s} n={len(paths):6d} acc {r['acc']:.2f} ap {r['ap']:.2f} r_acc {r['r_acc']:.2f} "
              f"f_acc {r['f_acc']:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    g = out["generators"].values()
    out["mean"] = {k: float(np.mean([v[k] for v in g])) for k in ("acc", "ap", "r_acc", "f_acc")}
    print("  mean", {k: round(v, 2) for k, v in out["mean"].items()})
    Path(args.out).write_text(json.dumps(out))


if __name__ == "__main__":
    main()
