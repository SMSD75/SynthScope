"""Parity, official side: the OFFICIAL NS-Net code (HorizonTEL/NS-Net @ 930c8aa) on a list of raw image files.
Usage: python parity_official.py <ns_net.pth> <blip_dir> <image_list.txt (one path per line)> <out.pt>
Patch shuffle seeded per image with crc32 of the RGB bytes (as SynthScope's eval); captions with BLIP base through
BlipProcessor-style PIL preprocessing + generate + decode(skip_special_tokens) (image_to_text.py). Dumps the inputs,
captions and logits for the whole list as one batch and one image at a time, plus the merged eval-mode state dict."""
import os
import random
import sys
import zlib

import pkg_resources
import packaging
import packaging.version

pkg_resources.packaging = packaging
# A clone of the official repo (github.com/HorizonTEL/NS-Net, checked out at 930c8aa): set NSNET_OFFICIAL_REPO to its path.
sys.path.insert(0, os.environ.get("NSNET_OFFICIAL_REPO", "./NS-Net"))

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from transformers import AutoTokenizer, BlipForConditionalGeneration, BlipImageProcessorPil

from data.PatchSelectionTransform import PatchSelectionTransform
from models.clip_models import CLIPModel
from options.test_options import TestOptions

ckpt, blip_dir, list_file, out = sys.argv[1:5]
paths = [l.strip() for l in open(list_file) if l.strip()]
sys.argv = [sys.argv[0]]
opt = TestOptions().parse(print_options=False)
model = CLIPModel(opt)
model.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
model.cuda().eval()
blip = BlipForConditionalGeneration.from_pretrained(blip_dir).cuda().eval()
tok = AutoTokenizer.from_pretrained(blip_dir)
proc = BlipImageProcessorPil.from_pretrained(blip_dir)
tf = T.Compose([PatchSelectionTransform(patch_size=32, num_patches=49), T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
xs, pvs, sizes = [], [], []
for p in paths:
    im = Image.open(p).convert("RGB")
    sizes.append(im.size)
    random.seed(zlib.crc32(np.ascontiguousarray(np.array(im)).tobytes()))
    xs.append(tf(im))
    pvs.append(proc(im, return_tensors="pt")["pixel_values"][0])
x, pv = torch.stack(xs).cuda(), torch.stack(pvs).cuda()
with torch.no_grad():
    caps = [tok.decode(o, skip_special_tokens=True) for o in blip.generate(pixel_values=pv)]
    caps1 = [tok.decode(blip.generate(pixel_values=pv[i:i + 1])[0], skip_special_tokens=True) for i in range(len(paths))]
    logit_batch = model(x, caps)["label"].flatten().cpu()
    logit_single = torch.cat([model(x[i:i + 1], caps[i:i + 1])["label"].flatten() for i in range(len(paths))]).cpu()
torch.save({"paths": paths, "sizes": sizes, "x": x.cpu(), "pv": pv.cpu(), "captions": caps, "captions_single": caps1,
            "logit_batch": logit_batch, "logit_single": logit_single,
            "merged_state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, out)
for p, c, a, b in zip(paths, caps, logit_batch.tolist(), logit_single.tolist()):
    print(f"{p.split('SynthScope/')[-1]:80s} {a:9.4f} {b:9.4f} {c!r}")
