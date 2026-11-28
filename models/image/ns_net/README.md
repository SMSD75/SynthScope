# NS-Net (`ns_net`)

**NS-Net: Decoupling CLIP Semantic Information through NULL-Space for Generalizable AI-Generated Image Detection**
(Yan, Wang, He, Li, Fu; IEEE TMM 2026) —
[paper (arXiv 2508.01248)](https://arxiv.org/abs/2508.01248) ·
[official code @ 930c8aa](https://github.com/HorizonTEL/NS-Net/tree/930c8aa) ·
[checkpoints (Google Drive folder)](https://drive.google.com/drive/folders/1hd46bcO7mWmgL6q7fCJWuFsgQr1ITFpO)

A CLIP image feature mixes what the picture shows (its semantics) with the traces that reveal how it was made. NS-Net
removes the first part. Each image gets a caption from BLIP; the captions of a batch are encoded by CLIP's text tower; the
image features are projected onto the **null space** of those text embeddings, so whatever direction the captions span
(the semantic content) is zeroed, and a linear head reads the rest. To make the artifact signal easier to see, the
detector does not look at the image itself but at a 224x224 image built from 49 of its 32x32 patches (Patch Selection:
the 24 lowest and the 25 highest spectral-entropy patches, i.e. the smoothest and the most textured ones).

## Pipeline (official, reproduced exactly)

```
image ─ Image.open(path).convert('RGB'), native resolution (no resize, no crop)
      ├─ BLIP view:  resize to 384x384 (PIL bicubic), /255, CLIP mean/std          → BLIP base → greedy caption
      └─ Patch Selection: crop H, W down to multiples of 32; 32x32 patches, row-major; spectral entropy per patch
            (gray, FFT power spectrum, -sum p log2 p); keep the 24 lowest + the 25 highest; shuffle the 49;
            paste them row-major into a black 224x224 image (7x7 grid); ImageNet mean/std
      → CLIP ViT-L/14 + LoRA (q, k, v of all 24 blocks; r 6, alpha 6)  →  features f [B, 768]
      → CLIP text tower on the batch's captions                         →  text features T [B, 768]
      → T = U S Vt;  rank = #(S > 1e-10);  V_null = Vt[rank:].T;  P = V_null V_null^T
      → logit = fc(f P)   (Linear 768 → 1);   P(fake) = sigmoid(logit)
```

The null space is built from the **whole batch** of caption embeddings (paper Sec. III-B), so a score depends on the other
images scored in the same batch. The official test batch is 32 (`--batch_size`).

Weights: the official `checkpoints/model_epoch_best.pth` (1.71 GB, sha256 `e1b48142…25016ec9`; 688 fp32 tensors, `clip_model.*`
and `fc.*`, 144 of them the LoRA `w_lora_{A,B}` of `q_proj`/`k_proj`/`v_proj`) holds the full fine-tuned CLIP ViT-L/14 (OpenAI
CLIP weights, MIT) with LoRA and the head, and loads key-for-key as `ns_net.pth`, so no CLIP download is needed. The BLIP
captioner is not in the checkpoint: it is `Salesforce/blip-image-captioning-base` (BSD-3-Clause) at revision
`82a37760796d32b1411fe092ab5d4e227313294b`, loaded from the folder `ns_net_blip/`.

## Getting the weights

```bash
# 1) the detector: the authors' Google Drive folder (the file is checkpoints/model_epoch_best.pth)
pip install gdown
gdown --folder https://drive.google.com/drive/folders/1hd46bcO7mWmgL6q7fCJWuFsgQr1ITFpO -O ns_net_drive
cp ns_net_drive/checkpoints/model_epoch_best.pth "$SYNTHSCOPE_CKPT_DIR/ns_net.pth"

# 2) the BLIP captioner, pinned
python - <<'EOF'
import os
from huggingface_hub import snapshot_download
snapshot_download("Salesforce/blip-image-captioning-base", revision="82a37760796d32b1411fe092ab5d4e227313294b",
                  local_dir=os.path.join(os.environ["SYNTHSCOPE_CKPT_DIR"], "ns_net_blip"),
                  allow_patterns=["*.json", "*.txt", "pytorch_model.bin"])
EOF
```

`ns_net_blip/` then holds `config.json`, `preprocessor_config.json`, `pytorch_model.bin`, `special_tokens_map.json`,
`tokenizer.json`, `tokenizer_config.json` and `vocab.txt`. The engine passes the folder to the model as
`ModelConfig.blip_path` (registry `aux_files`), and `ns_net` is listed as available only when both `ns_net.pth` and
`ns_net_blip/` exist. Licence: the NS-Net repository has no LICENSE file, so the checkpoint is not redistributed (not in the
model zoo, not on the Space); see `LICENSES.md`.

```bash
python benchmark/bench_eval.py --model ns_net --dataset <name> --bs 32      # batch 32, as the official test
synthscope detect image.png --model ns_net                                  # one image = a batch of 1
```

## SynthScope adaptations

| choice | reason |
|---|---|
| `official/loralib.py` = the NS-Net copy of loralib (`LinearLoRA`, `PlainMultiheadAttentionLoRA`, `apply_lora`), verbatim apart from dropped unused classes | `SynthScopeNSNetModel` keeps the official parameter names (`clip_model.*`, `fc.*`), so the checkpoint loads strictly (`ckpt_kind="official_ns_net"`); attribution and licence status in the header. In `eval()` the LoRA layers merge `B @ A * scaling` into the weight in place, as the official code does. |
| the BLIP captioner sits under `captioner.` and is declared in `pretrained_prefixes` | it is loaded from its own release, not from the checkpoint; frozen and kept in eval mode, also while the detector trains. Captions are greedy with the model's default generation config (`max_length` 20), decoded with `skip_special_tokens=True`, as `image_to_text.py`. |
| the transform step `ns_net_views` returns both inputs as one `[2, 3, 384, 384]` tensor | the engine, the benchmarks and the trainer move one tensor per image. View 0 is the BLIP input, view 1 the 224x224 Patch-Selection image in the top-left corner (zeros elsewhere). |
| the eval **shuffle is seeded per image** with `crc32` of the RGB bytes (`random.Random(seed).shuffle`, the same algorithm as the official `random.shuffle`) | the official shuffle uses the unseeded global RNG, so an official score changes from run to run; a seeded one makes every score repeatable. Training keeps the global `random.shuffle`. |
| BLIP preprocessing is the **PIL path** (resize 384x384 bicubic, `BlipImageProcessorPil` in transformers 5, the slow `BlipImageProcessor` of transformers 4) | it is what the official code runs; transformers 5's default torchvision `BlipImageProcessor` resizes slightly differently and changes some captions (below). |
| the engine scores **one image at a time**, so the null space is that of a batch of 1; `bench_eval` and the benchmark scripts use `--bs 32` | a score depends on its batch's other captions (see "Fidelity check"); batch 32 is the official test setting, and batch 1 is what the web app and `synthscope detect` can do. Use `--bs 32` to compare with the paper. |
| the spectral entropy is computed for all patches at once (the same numpy operations with a leading patch axis) | faster; bit-identical to the per-patch official function (checked in `tests/test_ns_net_smoke.py`). |
| `compute_loss` is the official objective: 0.2 x BCE with logits + 0.8 x supervised contrastive loss (temperature 0.07) on the projected features; only the LoRA tensors and `fc` train | `networks/trainer.py`. The official code reads precomputed captions; here they are generated from view 0 on the fly (the same greedy BLIP captions). Training transform `ns_net_views_train`: global `random.shuffle`, then `RandomHorizontalFlip` of the stitched image. |

## Fidelity check

The official code (`HorizonTEL/NS-Net` @ 930c8aa, unmodified, in a separate process) against SynthScope's pipeline on 15 raw
images from UFD, AIGCDetectBenchmark, AIGIBench, ARForensics and CNNDetection (256x256 to 2048x3616):

| | result |
|---|---|
| checkpoint | the 688 tensors load key-for-key (missing 0, unexpected 0) and are equal before and after the eval-mode LoRA merge |
| model inputs | both views are bit-identical to the official tensors |
| BLIP captions | identical on all 15 images |
| logits, scored as one batch and one image at a time | **bit-identical (max \|diff\| 0.0)** in both modes |
| official logits, batch of 15 vs one at a time | differ by up to 0.23: the batch-wise null space, not a SynthScope difference |

How much the remaining free choices of the official pipeline matter was measured on full UFD with the official code: batch 1
vs 32, the unseeded vs the crc32 shuffle, and PIL vs torchvision BLIP preprocessing change the 8-subset means by at most
0.02 points (F.Acc 97.03-97.05, AP 99.86). The torchvision preprocessing changes 116 of the 10,000 captions, which is why the PIL
path is the one used here. The tests are `tests/test_ns_net_smoke.py` (tiny random CLIP and BLIP, no weights needed).

## Results

Filled in by the reproduction (per-benchmark tables: paper vs the official checkpoint scored by SynthScope).
