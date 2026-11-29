"""Parity, SynthScope side: SynthScopeNSNetModel (built from conf/model/image/ns_net.yaml through the engine's
_build_model, official checkpoint loaded strictly) and the ns_net_views transform on the same files; compares with the
dump of parity_official.py: raw state dict, merged eval state dict, input tensors, captions and logits.
Usage (from the repository root): python repro/ns_net/parity_ours.py <ns_net.pth> <blip_dir> <parity_official.pt> <out.json>"""
import json
import sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[2])   # the repository root (this file is repro/ns_net/parity_ours.py)
sys.path.insert(0, ROOT)

import torch
from PIL import Image

from config_utils import compose_config
from interface.backend.engine import _build_model
from interface.backend.registry import model_transform

ckpt, blip_dir, dump, out = sys.argv[1:5]
ref = torch.load(dump, weights_only=False)
cfg = compose_config(["model@ModelConfig=image/ns_net", f"ModelConfig.blip_path={blip_dir}"])
model = _build_model(cfg)
sd = torch.load(ckpt, map_location="cpu", weights_only=True)
missing, unexpected = model.load_state_dict(sd, strict=False)
res = {"missing_outside_captioner": [k for k in missing if not k.startswith("captioner.")], "unexpected": unexpected}
ours = {k: v for k, v in model.state_dict().items() if not k.startswith("captioner.")}
res["raw_state_dict"] = {"keys_equal": sorted(ours) == sorted(sd), "n": len(sd),
                         "all_tensors_equal": all(torch.equal(ours[k], sd[k]) for k in sd)}
model = model.cuda().float().eval()
# state_dict() returns the LoRA weights unmerged, so the eval-mode (merged) weights are read from the live parameters
# (like the official eval-mode state dict); buffers come from state_dict().
live = dict(model.named_parameters())
merged = {k: live.get(k, v).detach().cpu() for k, v in model.state_dict().items() if not k.startswith("captioner.")}
om = ref["merged_state_dict"]
res["merged_state_dict"] = {"keys_equal": sorted(merged) == sorted(om),
                            "n_equal": sum(torch.equal(merged[k], om[k]) for k in om),
                            "max_abs_diff": max(float((merged[k] - om[k]).abs().max()) for k in om)}
tf = model_transform("image/ns_net")
x = torch.stack([tf(Image.open(p).convert("RGB")) for p in ref["paths"]])
res["patch_view_equal"] = bool(torch.equal(x[:, 1, :, :224, :224], ref["x"]))
res["blip_view_equal"] = bool(torch.equal(x[:, 0], ref["pv"]))
with torch.no_grad():
    xc = x.cuda()
    caps = model.caption(xc[:, 0])
    logit_batch = model(xc).flatten().cpu()
    logit_single = torch.cat([model(xc[i:i + 1]).flatten() for i in range(len(x))]).cpu()
res["captions_equal"] = caps == ref["captions"]
res["captions_batch_vs_single_official"] = sum(a != b for a, b in zip(ref["captions"], ref["captions_single"]))
res["logit_batch_max_abs_diff"] = float((logit_batch - ref["logit_batch"]).abs().max())
res["logit_single_max_abs_diff"] = float((logit_single - ref["logit_single"]).abs().max())
res["official_batch_vs_single_max_abs_diff"] = float((ref["logit_batch"] - ref["logit_single"]).abs().max())
res["verdict_agree"] = bool(((logit_batch > 0) == (ref["logit_batch"] > 0)).all())
res["images"] = [{"path": p.split("SynthScope/")[-1], "size": list(s), "caption": c, "official_logit": float(a),
                  "synthscope_logit": float(b)}
                 for p, s, c, a, b in zip(ref["paths"], ref["sizes"], caps, ref["logit_batch"], logit_batch)]
Path(out).write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "images"}, indent=1))
for r in res["images"]:
    print(f"{r['path']:70s} {r['size']} off {r['official_logit']:9.4f} ours {r['synthscope_logit']:9.4f} {r['caption']!r}")
