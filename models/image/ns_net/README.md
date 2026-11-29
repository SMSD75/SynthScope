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
| `official/loralib.py` = the NS-Net copy of loralib (`LinearLoRA`, `PlainMultiheadAttentionLoRA`, `apply_lora`), verbatim apart from dropped unused classes | `SynthScopeNSNetModel` keeps the official parameter names (`clip_model.*`, `fc.*`), so the checkpoint loads strictly (`ckpt_kind="official_ns_net"`); attribution and licence status in the header. In `eval()` the LoRA layers merge `B @ A * scaling` into the weight in place, as the official code does; `SynthScopeNSNetModel.state_dict()` always returns the **unmerged** weights (the live parameters are not touched), so a checkpoint saved after a validation pass in eval mode has the layout of the official release and does not get merged twice on loading. |
| the BLIP captioner sits under `captioner.` and is declared in `pretrained_prefixes` | it is loaded from its own release, not from the checkpoint; frozen and kept in eval mode, also while the detector trains. Captions are greedy with the model's default generation config (`max_length` 20), decoded with `skip_special_tokens=True`, as `image_to_text.py`. |
| the transform step `ns_net_views` returns both inputs as one `[2, 3, 384, 384]` tensor | the engine, the benchmarks and the trainer move one tensor per image. View 0 is the BLIP input, view 1 the 224x224 Patch-Selection image in the top-left corner (zeros elsewhere). The web app's "input size" field reports the tensor's 384x384; the detector itself sees only the 224x224 image, and only BLIP sees 384x384 (the model-input note of the app says so). |
| the eval **shuffle is seeded per image** with `crc32` of the RGB bytes (`random.Random(seed).shuffle`, the same algorithm as the official `random.shuffle`) | the official shuffle uses the unseeded global RNG, so an official score changes from run to run; a seeded one makes every score repeatable. Training keeps the global `random.shuffle`. |
| BLIP preprocessing is the **PIL path** (resize 384x384 bicubic, `BlipImageProcessorPil` in transformers 5, the slow `BlipImageProcessor` of transformers 4) | it is what the official code runs; transformers 5's default torchvision `BlipImageProcessor` resizes slightly differently and changes some captions (below). |
| the engine scores **one image at a time**, so the null space is that of a batch of 1 (the sampled frames of a video are scored as one batch, their captions forming one null space); `bench_eval` and the benchmark scripts use `--bs 32` | a score depends on its batch's other captions (see "Fidelity check"); batch 32 is the official test setting, and batch 1 is what the web app and `synthscope detect` can do. Use `--bs 32` to compare with the paper. |
| the spectral entropy is computed for all patches at once (the same numpy operations with a leading patch axis) | faster; bit-identical to the per-patch official function (checked in `tests/test_ns_net_smoke.py`). |
| `compute_loss` is the official objective: 0.2 x BCE with logits + 0.8 x supervised contrastive loss (temperature 0.07) on the projected features; only the LoRA tensors and `fc` train | `networks/trainer.py`. The official code reads precomputed captions; here they are generated from view 0 on the fly (the same greedy BLIP captions). Training transform `ns_net_views_train`: global `random.shuffle`, then `RandomHorizontalFlip` of the stitched image. Training from the OpenAI CLIP weights needs `ModelConfig.clip_pretrained=true`; the generic SynthScope trainer optimizer (AdamW with weight decay) is not the official recipe (Adam, lr 1e-4, betas 0.9 / 0.999, batch 32, 2 epochs), and no trainer recipe is shipped here. |

## Fidelity check

The official code (`HorizonTEL/NS-Net` @ 930c8aa, in a separate process; its files are not edited, the harness only sets `pkg_resources.packaging = packaging` before importing the official `clip.py`, which needs it with setuptools 70) against SynthScope's pipeline on 15 raw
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

**Verdict: reproduced on all four benchmarks the paper reports (UniversalFakeDetect, AIGCDetectBenchmark, AIGIBench,
ARForensics): the official checkpoint, run through SynthScope, matches every aggregate of the paper's Tables I-V to within
0.1 points, and every per-subset cell to within 1 point except one AP value (ADM, below) where the paper disagrees with
the authors' own log.** The pipeline is a faithful port (see "Fidelity check"), so the numbers below are the official
model's. There is no SynthScope-trained model (`SynthScope_train` = "—"): the released checkpoint is the only one evaluated.

Paper = Tables I-V of arXiv 2508.01248 (v5). SynthScope_official = the released checkpoint scored by
`benchmark/bench_eval.py --model ns_net --bs 32 --device cuda` (commit 91e8d23), on the full test sets.

**Protocol (every number below)**: native resolution (no resize, no crop); Patch Selection with the per-image crc32 shuffle;
BLIP base captions (PIL preprocessing); **batch 32** in `bench_eval` order (reals, then fakes, each sorted), so each batch's null
space comes from 32 captions; threshold 0.5 on P(fake); R.Acc / F.Acc = accuracy on the real / fake images of a subset,
acc = (R.Acc + F.Acc)/2 (equal to the pooled accuracy of the official `validate.py` on balanced subsets), AP = average precision.
The paper's aggregates: Table I mAcc = mean over 18 columns (R.Acc + 17 F.Acc), Table III Acc = mean of the per-subset acc,
Table IV Average = mean over Real + 15 F.Acc columns, Table V Acc / AP per subset and mean. Tolerance for "reproduced": 1.0 point
per cell. Batch size matters little here: on full UFD the official code scores 98.46 / 99.86 acc / AP at batch 32 and 98.47 /
99.86 at batch 1, so the means barely depend on the batch size on UFD, as measured (individual logits do, see "Fidelity check").

| Benchmark (paper table) | Metric | Paper | SynthScope_official | SynthScope_train |
|---|---|---:|---:|:-:|
| UniversalFakeDetect, 8 subsets (III) | R.Acc / F.Acc / Acc / AP | 99.9 / 97.0 / 98.5 / 99.9 | **99.90 / 97.03 / 98.46 / 99.86** | — |
| AIGCDetectBenchmark, 17 columns (I, II) | R.Acc / mAcc (18 col.) / mAP | 97.7 / 93.2 / 99.2 | **97.75 / 93.17 / 99.19** | — |
| AIGIBench, 15 columns of 25 subsets (IV) | Real / Average | 88.0 / 87.0 | **88.06 / 87.03** | — |
| ARForensics, 7 subsets (V) | Acc / AP | 98.3 / 99.7 | **98.33 / 99.68** | — |

Gaps: every UFD subset is within 0.3; every AIGCDetect F.Acc within 0.9 (Midjourney -0.83, Deepfake +0.67, DALLE2 +0.60) and
every AP within 1 point except **ADM AP 98.04 vs the paper's 100.0**: the authors' own `log_test.log` in their repository reports
ADM AP 97.9, so that cell of the paper disagrees with their log, not with SynthScope. Every AIGIBench F.Acc is within 0.6.
Every ARForensics subset is within 0.2. On all 25 AIGIBench test subsets (10 of them are not in the paper's table) the mean
R.Acc / F.Acc / AP is 88.27 / 66.53 / 83.04 against 88.3 / 66.6 / 83.0 in the official log. Several AIGIBench subsets
(the face swaps, DALL-E 3, CommunityAI, SocialRF) have a very low F.Acc (0.03 to 21.4), as in the authors' log: SynthScope reproduces that too.

Data notes: UFD = the 8 diffusion / guided subsets of the Universal Fake Detect test set (1000 real + 1000 fake each; the LAION
reals for all but `guided`, which uses ImageNet reals). AIGCDetectBenchmark: the 16 GAN / diffusion columns come from its test
folders (the extra `sd_xl` folder is not a paper column and is left out of the tables below), the Deepfake column from the
CNNDetection test set (`deepfake`); the 16 AIGCDetect folders alone give R.Acc 97.67. AIGIBench was scored in two halves (`--select`,
13 + 12 subsets) and is one benchmark of 25 subsets. The `means` stored in `repro/bench_results/ns_net_*.json` and
`repro/MASTER_RESULTS.jsonl` are plain means over the folders of one run (e.g. 96.47 acc for the 17 AIGCDetect folders, `sd_xl` included),
not the paper's aggregates; the aggregates above are recomputed by `repro/ns_net/compare.py`
(`repro/ns_net/paper_vs_synthscope.{json,txt}`). Fidelity evidence and the official-code runs are in `repro/ns_net/`.

### Per-subset results

Values in brackets are the difference to the paper, in points.

**Table III: UniversalFakeDetect (8 subsets, 1000 real + 1000 fake each)**

| subset | Paper F.Acc | SynthScope F.Acc | Paper AP | SynthScope AP | SynthScope R.Acc |
|---|---:|---:|---:|---:|---:|
| guided | 85.3 | 85.40 (+0.10) | 99.4 | 99.38 (-0.02) | 99.90 |
| glide_50_27 | 96.7 | 96.90 (+0.20) | 99.9 | 99.82 (-0.08) | 99.90 |
| glide_100_10 | 98.0 | 97.80 (-0.20) | 99.9 | 99.91 (+0.01) | 99.90 |
| glide_100_27 | 96.4 | 96.10 (-0.30) | 99.8 | 99.79 (-0.01) | 99.90 |
| ldm_100 | 100.0 | 100.00 (+0.00) | 100.0 | 100.00 (+0.00) | 99.90 |
| ldm_200 | 100.0 | 100.00 (+0.00) | 100.0 | 100.00 (+0.00) | 99.90 |
| ldm_200_cfg | 100.0 | 100.00 (+0.00) | 100.0 | 100.00 (+0.00) | 99.90 |
| dalle | 100.0 | 100.00 (+0.00) | 100.0 | 100.00 (+0.00) | 99.90 |
| **mean** | **97.0** | **97.03** | **99.9** | **99.86** | **99.90** (paper 99.9) |

Mean Acc (the mean over subsets of (R.Acc + F.Acc)/2): paper 98.5, SynthScope **98.46**.

**Tables I/II: AIGCDetectBenchmark (17 columns; the Deepfake column from the CNNDetection test set)**

| column | Paper F.Acc | SynthScope F.Acc | Paper AP | SynthScope AP | SynthScope R.Acc |
|---|---:|---:|---:|---:|---:|
| progan | 100.0 | 99.90 (-0.10) | 100.0 | 100.00 (+0.00) | 100.00 |
| cyclegan | 99.9 | 100.00 (+0.10) | 100.0 | 99.98 (-0.02) | 99.32 |
| biggan | 100.0 | 99.90 (-0.10) | 99.7 | 99.70 (+0.00) | 83.05 |
| stylegan | 95.7 | 95.64 (-0.06) | 99.8 | 99.74 (-0.06) | 100.00 |
| stylegan2 | 98.6 | 98.64 (+0.04) | 99.9 | 99.90 (+0.00) | 100.00 |
| gaugan | 98.5 | 98.06 (-0.44) | 97.0 | 96.56 (-0.44) | 80.92 |
| stargan | 100.0 | 100.00 (+0.00) | 100.0 | 100.00 (+0.00) | 100.00 |
| whichfaceisreal | 68.9 | 69.00 (+0.10) | 99.5 | 99.28 (-0.22) | 100.00 |
| Deepfake (CNNDetection) | 60.6 | 61.27 (+0.67) | 95.2 | 96.13 (+0.93) | 99.04 |
| stable_diffusion_v_1_4 | 100.0 | 100.00 (+0.00) | 100.0 | 100.00 (+0.00) | 99.97 |
| stable_diffusion_v_1_5 | 99.9 | 99.89 (-0.01) | 100.0 | 99.98 (-0.02) | 99.92 |
| ADM | 85.3 | 84.85 (-0.45) | 100.0 | 98.04 (-1.96) (see below) | 99.92 |
| Glide | 97.2 | 97.23 (+0.03) | 99.8 | 99.82 (+0.02) | 99.97 |
| Midjourney | 77.4 | 76.57 (-0.83) | 97.0 | 97.14 (+0.14) | 99.93 |
| wukong | 100.0 | 99.88 (-0.12) | 100.0 | 100.00 (+0.00) | 99.87 |
| VQDM | 98.9 | 99.08 (+0.18) | 100.0 | 99.97 (-0.03) | 99.90 |
| DALLE2 | 98.8 | 99.40 (+0.60) | 100.0 | 99.97 (-0.03) | 100.00 |
| **mean** | **mAcc 93.2** | **mAcc 93.17** | **mAP 99.2** | **mAP 99.19** | **97.75** (paper R.Acc 97.7) |

**Table IV: AIGIBench (the 15 columns of the paper's table; F.Acc)**

| subset | Paper F.Acc | SynthScope F.Acc | SynthScope R.Acc |
|---|---:|---:|---:|
| R3GAN | 98.5 | 98.38 (-0.12) | 87.44 |
| StyleGAN3 | 99.6 | 99.69 (+0.09) | 86.84 |
| StyleGAN-XL | 99.3 | 99.22 (-0.08) | 85.76 |
| StyleSwim | 99.8 | 99.87 (+0.07) | 85.69 |
| FLUX1-dev | 96.2 | 96.20 (+0.00) | 85.78 |
| Midjourney | 94.8 | 94.83 (+0.03) | 64.13 |
| GLIDE | 96.6 | 97.02 (+0.42) | 90.09 |
| Imagen3 | 99.5 | 99.56 (+0.06) | 85.96 |
| SD3 | 99.9 | 99.87 (-0.03) | 88.44 |
| SDXL | 99.9 | 99.87 (-0.03) | 88.44 |
| BLIP | 100.0 | 100.00 (+0.00) | 98.40 |
| Infinite_ID | 92.2 | 92.78 (+0.58) | 87.58 |
| IP_Adapter | 99.8 | 99.80 (+0.00) | 86.64 |
| SocialRF | 18.4 | 18.30 (-0.10) | 99.70 |
| CommunityAI | 8.9 | 9.02 (+0.12) | 100.00 |
| **Average (Real + 15 F.Acc)** | **87.0** | **87.03** | |
| **Real (mean R.Acc over the 15 subsets)** | **88.0** | | **88.06** |

**All 25 AIGIBench test subsets against the authors' own `log_test.log` (R.Acc / F.Acc / AP)**

| subset | official log | SynthScope |
|---|---:|---:|
| SD3 | 89.1 / 99.9 / 98.9 | 88.44 / 99.87 / 98.64 |
| R3GAN | 87.0 / 98.5 / 91.3 | 87.44 / 98.38 / 92.89 |
| SocialRF | 99.6 / 18.4 / 74.6 | 99.70 / 18.30 / 72.85 |
| BLIP | 98.4 / 100.0 / 100.0 | 98.40 / 100.00 / 99.97 |
| CommunityAI | 100.0 / 8.9 / 54.0 | 100.00 / 9.02 / 54.78 |
| GLIDE | 90.3 / 96.6 / 96.1 | 90.09 / 97.02 / 96.31 |
| E4S | 78.7 / 4.4 / 49.4 | 78.36 / 4.36 / 48.86 |
| Imagen3 | 86.0 / 99.5 / 95.9 | 85.96 / 99.56 / 96.61 |
| InSwap | 90.7 / 16.9 / 67.5 | 90.84 / 17.18 / 66.95 |
| FaceSwap | 90.3 / 11.1 / 62.5 | 90.16 / 11.18 / 62.37 |
| Infinite_ID | 87.8 / 92.2 / 91.8 | 87.58 / 92.78 / 91.99 |
| ProGAN | 100.0 / 100.0 / 100.0 | 100.00 / 99.90 / 100.00 |
| FLUX1-dev | 85.7 / 96.2 / 94.1 | 85.78 / 96.20 / 94.99 |
| StyleSwim | 85.8 / 99.8 / 97.8 | 85.69 / 99.87 / 97.27 |
| SDXL | 88.4 / 99.9 / 98.2 | 88.44 / 99.87 / 98.16 |
| SimSwap | 90.5 / 21.7 / 69.5 | 90.38 / 21.38 / 69.48 |
| IP_Adapter | 86.6 / 99.8 / 96.2 | 86.64 / 99.80 / 97.08 |
| DALLE-3 | 86.2 / 0.1 / 42.2 | 86.26 / 0.03 / 41.67 |
| StyleGAN-XL | 85.7 / 99.3 / 96.1 | 85.76 / 99.22 / 96.67 |
| WFIR | 100.0 / 69.3 / 99.4 | 100.00 / 69.00 / 99.28 |
| StyleGAN3 | 86.9 / 99.6 / 99.4 | 86.84 / 99.69 / 99.32 |
| PhotoMaker | 86.3 / 41.9 / 67.8 | 85.98 / 41.98 / 68.06 |
| Midjourney | 64.4 / 94.8 / 90.0 | 64.13 / 94.83 / 89.84 |
| BlendFace | 77.3 / 16.2 / 54.4 | 77.22 / 14.82 / 54.20 |
| InstantID | 86.9 / 78.9 / 87.7 | 86.60 / 79.11 / 87.77 |
| **mean (25)** | **88.3 / 66.6 / 83.0** | **88.27 / 66.53 / 83.04** |

**Table V: ARForensics (7 subsets; Acc = (R.Acc + F.Acc)/2)**

| subset | Paper Acc | SynthScope Acc | Paper AP | SynthScope AP | SynthScope R.Acc / F.Acc |
|---|---:|---:|---:|---:|---:|
| LlamaGen | 99.2 | 99.20 (+0.00) | 99.9 | 99.92 (+0.02) | 99.93 / 98.47 |
| Janus_Pro | 99.9 | 99.95 (+0.05) | 100.0 | 99.99 (-0.01) | 99.93 / 99.97 |
| VAR | 98.1 | 98.20 (+0.10) | 99.8 | 99.86 (+0.06) | 99.95 / 96.45 |
| Infinity | 100.0 | 99.98 (-0.02) | 100.0 | 100.00 (+0.00) | 99.98 / 99.98 |
| Open_MAGVIT2 | 91.2 | 91.36 (+0.16) | 98.0 | 98.01 (+0.01) | 99.90 / 82.82 |
| Switti | 99.9 | 99.79 (-0.11) | 100.0 | 99.98 (-0.02) | 99.88 / 99.70 |
| RAR | 99.9 | 99.86 (-0.04) | 100.0 | 100.00 (+0.00) | 99.92 / 99.80 |
| **mean** | **98.3** | **98.33** | **99.7** | **99.68** | |


Tags (`repro/bench_results/`): `ns_net_ufd`, `ns_net_aigcdetect`, `ns_net_deepfake`, `ns_net_aigibench_a`, `ns_net_aigibench_b`,
`ns_net_arforensics` (A5000, batch 32). Their per-image scores are not kept in the repository.

### Official code on the same data

The official code itself (`repro/ns_net/official_bench.py`: the same file lists and batch order as `bench_eval`, crc32 shuffle, PIL BLIP,
batch 32) on full UFD gives the **same per-image probabilities as SynthScope** (max |diff| 0.0 over 16,000 scores) and the means
98.46 / 99.86 / 99.90 / 97.03 (acc / AP / R.Acc / F.Acc). The remaining free choices of the official pipeline do not move the means by more than
0.02 points (the unseeded shuffle 98.47 / 99.86 / 99.90 / 97.04; batch 1 98.47 / 99.86 / 99.90 / 97.05; torchvision BLIP preprocessing 98.46 / 99.86 /
99.90 / 97.03). Summaries: `repro/ns_net/official_ufd_runs_summary.json`.

### Limits

Evaluation only: no SynthScope-trained checkpoint. A score depends on the other captions of its batch, so a single image
(`synthscope detect`, the web app) is scored with a null space built from its own caption alone; use `--bs 32` to compare with
the paper. Licence: the NS-Net repository has no LICENSE file, so the checkpoint is not redistributed (see `LICENSES.md`).
