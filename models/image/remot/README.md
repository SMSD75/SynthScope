# ReMoT (`remot`)

**Reading, Not Adapting: Unlocking Frozen Visual Knowledge for AI-Generated Image Detection** (Guo, Dong and Gu,
Fudan University; arXiv 2611.34719) — [paper](https://arxiv.org/abs/2611.34719) ·
[official code](https://github.com/yunncheng/ReMoT) ·
[weights](https://huggingface.co/Yunncheng/ReMoT)

ReMoT keeps a DINOv3 ViT-L/16 frozen and trains only a reader on top of it. The backbone sees two aligned views of
the same image, the RGB pixels and their one-level wavelet (DWT) subbands, as two token streams in one joint attention
per block; a fusion query reads both streams in every block and a linear head on it gives the real / fake logits. Only
the fusion query and the head are trained: 3,074 parameters, on the GenImage SD v1.4 train split alone. The released
checkpoint `remot-vitl16.pth` is the paper's "Shared + merged queries" equivalent implementation (Appendix C).

## Pipeline (official, reproduced exactly)

```
image ─ Resize(336, bicubic) on the short side ─ CenterCrop(336) ─ ToTensor (float [0, 1])       (data/datasets.py)
      ─ RGB view: ImageNet Normalize(x)                                         [3, 336, 336]
      ─ DWT view: DWTForward(J=1, wave='db2', mode='zero') on the un-normalized x, subbands cropped to
                  168 x 168 and concatenated [LL, LH, HL, HH]                   [12, 168, 168]
      → two patch stems (16 x 16 on the RGB view, 8 x 8 on the DWT view): 441 patches each
      → tokens = [CLS_rgb, 4 registers, patches_rgb, CLS_dwt, 4 registers, patches_dwt, fusion query]
      → 24 MoT blocks (DINOv3 ViT-L/16 weights, one physical slot for both views), staged joint attention:
        the first s = 9 blocks: each view attends only to itself;
        from block 9 on: its registers and patches also read the other view's registers and patches (patches only
        within a window w = 5);
        the fusion query reads both streams in every block
      → ln_post → head_fusion on the fusion query → logits [2];  P(fake) = softmax(logits)[:, 1]
```

The released model has K = 2 fusion queries; they are identical, so the release stores one and records the
multiplicity (a log(2) bias on the fusion-key logit keeps the computation of two; the official
`restore_query_multiplicity`). The two views share one frozen backbone (`slot_mapping = (0, 0)`), and the auxiliary
per-view heads are pruned: 349 tensors, 303,948,802 values.

Weights: `remot-vitl16.pth` (HF `Yunncheng/ReMoT` @ e6d6a04, 1,215,907,084 bytes, sha256 `e08d434c…ccfe37`) holds the
DINOv3 ViT-L/16 weights and the readout and loads key-for-key as `remot.pth`; the gated DINOv3 weights are not needed
for inference.

## SynthScope adaptations

| choice | reason |
|---|---|
| `official/` = the official `ReMoT` class, MoT blocks, views, weight sharing, `extract_dwt`, `init_from_dinov3` and `TensorPerturbations` (github.com/yunncheng/ReMoT @ 7e05de1, Apache-2.0; only imports moved) | `SynthScopeReMoTModel` subclasses the official class in the layout of its evaluation model (`models/build.py::build_evaluation_model`), so the release loads strictly with no key remap. |
| `forward` takes images in [0, 1] and builds both views itself (ImageNet normalization for RGB, `extract_dwt` on the un-normalized image, fp32) | one tensor feeds the registry transform, the engine and the trainer; the official dataset builds the views per image on the CPU, so the logits differ by float rounding only (see the fidelity check). |
| the registry transform is `resize_short_336_bicubic`, `center_crop_336`, `to_dtype` (no normalization) | `Resize(336, BICUBIC)`, `CenterCrop(336)` and `ToTensor`, bit for bit; the `to_dtype` step on a PIL image is `ToTensor`. |
| the 336-pixel crop is cut from the short side for every input, so an image smaller than 336 is up-sampled | the official eval rule; no tiling or native-resolution scoring. |
| `compute_loss` = class-weighted cross-entropy on the fused logits (weights [1, `cls_weight_fake` = 1.5]) | the official loss with the auxiliary heads off; the official per-epoch `lambda_fuse` schedule (0.5, then 1) only scales it and is not applied. |
| `dinov3_path` (null by default) | set it to a local HF DINOv3 ViT-L/16 directory to start from the official initialisation (DINOv3 weights, layer scale and RoPE augmentation from its config); with null the weights come from `remot.pth`. Its options take precedence over `arch_overrides`. |
| the train transform list (`random_resized_crop_336_bicubic`, `random_horizontal_flip`, `to_dtype`, `remot_perturb`) | the official training augmentation (blur / JPEG / resize / noise perturbations on the [0, 1] tensor, kornia). |

## Fidelity check

The unmodified official code (checkout @ 7e05de1: `models/build.py::build_evaluation_model` on the released
`remot-vitl16.pth` and the official eval preprocessing of `data/datasets.py`) against the detector as SynthScope serves
it (`synthscope.load('remot')`: the engine's strict load of `remot.pth`; `bench_eval`'s `_open_rgb` → registry
transform → `Engine._fake_prob`). RTX A5000, fp32, code @ e4924a5 (jobs 305739 official side, 305759 SynthScope side),
on 48 raw files:

* 2 each from GenImage (ADM, BigGAN, Midjourney, VQDM, Wukong reals), AIGCDetect (WhichFaceIsReal, StyleGAN2, DALL-E 2,
  CycleGAN), EvalGEN, SynthWildX, WildRF, UniversalFakeDetect (LAION, Guided), AIGIBench (SocialRF, FLUX.1-dev),
  Mirage-Test (Anime, Human; 4000x6000 to 5760x3840 JPEGs), Synthbuster (DALL-E 2) and CNNDetection (Deepfake);
* 8 synthesised format variants of one image: grayscale L PNG, 16-bit I;16 PNG, palette P PNG, RGBA PNG, CMYK JPEG,
  WebP, a 96x72 PNG (smaller than the crop) and a 337x900 JPEG. Sizes 96x72 to 6000x4000.

Results:

* state dict: **349 / 349 tensors bit-identical** to the official evaluation model (same keys and shapes, 303,948,802
  values); the trainable readout has 3,074 parameters (`cls_token_fusion` 1,024 + `head_fusion` 2,050),
* preprocessed RGB view: **48 / 48 bit-identical** to the official one,
* logits: max |difference| **2.5e-6** (one image at a time) and **1.5e-5** (one batch of 48) against the official model,
  whose own batch-versus-single difference is 2.8e-5; P(fake) through `bench_eval`: max |difference| 6.6e-6, **48 / 48
  verdicts agree**. The DWT view is computed inside `forward` on the GPU while the official code computes it on the CPU
  per image: float rounding only.

The unmodified official evaluation (`main_finetune.py --eval true`, started through a 10-line launcher that only binds
the `timm.optim.nadam.Nadam` name, renamed in timm 1.0.27; evaluation never builds the optimizer; job 305741) on our
files gives the same subset scores as `bench_eval`:

| Subset | official `main_finetune.py --eval` | `bench_eval` |
|---|---:|---:|
| SynthWildX DALL-E 3 / Firefly / Midjourney | 90.89 / 88.04 / 91.07 | 90.89 / 88.04 / 91.07 |
| Mirage-Test Animal · Human · Object · Scene · Anime (fake acc) | 83.24 · 89.76 · 79.48 · 83.23 · 84.82 | identical |
| WildRF Facebook / Reddit / Twitter | 95.63 / 93.20 / 93.75 | 95.62 / 93.20 / 93.70 |

The WildRF difference is the file set: the official loader reads only `.png`, `.jpg`, `.jpeg` and `.webp` and found 1054
real / 1187 fake files; `bench_eval` scores all 1251 / 1252 WildRF files.

## Training data and the checkpoint

The paper trains on the **GenImage SD v1.4 train split only**: 10 epochs (1 warm-up), batch size 96, NAdam at a learning
rate of 7.5e-5 with weight decay 0.05, class-weighted cross-entropy (fake weight 1.5), and blur / JPEG / resize / noise
augmentation. The model has s = 9, w = 5, K = 2 fusion queries and a one-level db2 DWT at 336 x 336 inputs; 3,074
parameters are trainable, the rest (the DINOv3 backbone) is frozen. The released model is the paper's "Shared + merged
queries" equivalent implementation (Appendix C, 303.95M stored parameters).

SynthScope does not train ReMoT (SynthScope_train "—"): no training recipe is wired. `compute_loss`, the official
train transform list and the DINOv3 initialisation (`dinov3_path`) exist, and the smoke test checks that only the
readout receives gradients, but no run was made. The numbers below are for the released checkpoint.

## Results

Target: the paper's tables for the released ReMoT. SynthScope_official = the released checkpoint run through SynthScope
(`bench_eval.py --model remot`); SynthScope_train = "—" (see above).

**Metric.** As the paper (Sec. 4.1, Appendix A): balanced accuracy per subset (the mean of real and fake accuracy) at
the fixed threshold 0.5; fake-only subsets (all of EvalGEN, Mirage-Test Anime) report the fake accuracy; subsets are
averaged within a group and reported as mean ± sample standard deviation over subsets; the eight-group average weights
the groups equally. GI-QF96 and AIGCB-QF96 JPEG-compress only the synthetic images at quality 96 (`bench_eval
--jpeg-fakes 96`, an in-memory PIL round trip, as for DDA) and leave the reals untouched. mAP is shown where
`bench_eval` computes it.

| Group (paper table) | Paper | SynthScope_official | SynthScope_train | Status |
|---|---:|---:|:-:|---|
| **GI-QF96**, GenImage full val split, 100,000 images, fakes JPEG q96 (T2) | 92.3 ± 7.2 | **92.31 ± 7.19** (mAP 98.24) | — | **reproduced**: all 8 subsets within 0.05 |
| **AIGCB-QF96**, AIGCDetectBenchmark 17 subsets, 152,598 images, fakes JPEG q96 (T3) | 89.1 ± 9.8 | **89.05 ± 9.76** (mAP 95.95) | — | **reproduced**: all 17 subsets within 0.06 |
| **EvalGEN**, 5 generators, 55,298 fakes, fake accuracy (T8) | 96.3 ± 3.6 | **95.90 ± 4.57** (mAP 99.79 with the 5,000 MSCOCO reals) | — | **close**: -0.4; Flux 88.54 vs 91.1 (-2.6), the others within 0.7 |
| **Mirage-Test**, 5 categories (T4) | 84.1 | **84.11 ± 3.72** | — | **reproduced**: every class accuracy within 0.03 of Table 4 |
| **SynthWildX**, 3 subsets, the 2,539 images still online (1,239 real / 1,300 fake of the original 2,000 fakes) (T5) | 90.0 ± 1.7 | **90.00 ± 1.70** (mAP 95.71) | — | **reproduced**: all 3 subsets within 0.06 |
| **WildRF**, 3 subsets, full test split (1,251 real / 1,252 fake) (T5) | 94.2 ± 1.3 | **94.17 ± 1.28** (mAP 98.34) | — | **reproduced**: within 0.1 per subset |
| Synthbuster, 9 generators x 1,000 fakes (T7) | 93.5 ± 2.0 (RAISE-1k reals) | 97.39 ± 1.98 with 5,000 MSCOCO val2017 reals (not like-for-like) | — | **not reproducible**: the RAISE-1k reals are behind a registration form; fake accuracies below |
| Chameleon (T1) | 90.2 | — | — | not run: the dataset is available by request only |
| Six-group mean (GI-QF96, AIGCB-QF96, EvalGEN, Mirage-Test, SynthWildX, WildRF) | 91.0 (mean of the paper's six group values) | 90.92 | — | derived here, not printed in the paper |

"T" is the table of the paper (arXiv 2611.34719). The paper's eight-group average, 91.2 ± 3.8, is not comparable: two
of its groups (Synthbuster, Chameleon) are not run like for like.

**Verdict.** SynthScope's ReMoT is identical to the official model (see the fidelity check), and the released
checkpoint reproduces the paper on five groups: GI-QF96, AIGCB-QF96, Mirage-Test and WildRF are the paper's data
(GI-QF96, AIGCB-QF96 and WildRF within 0.1 in every subset; Mirage-Test with every class accuracy within 0.03 of Table 4),
and SynthWildX, the 2,539 images still online, matches within 0.06 in every subset. EvalGEN is close (0.4 below; Flux is 2.6
below). Synthbuster cannot be compared (different reals) and Chameleon is not held.

### Per subset

GI-QF96 (balanced accuracy; the paper's Table 2). Real accuracy is 98.55 to 99.23 on every subset; fake accuracy is
ADM 59.92, GLIDE 79.42, Midjourney 73.20, BigGAN 84.52, VQDM 91.53 and about 99 for SD and Wukong.

| Subset | Paper | SynthScope_official |
|---|---:|---:|
| Midjourney | 86.1 | 86.10 |
| SD v1.4 | 99.0 | 98.95 |
| SD v1.5 | 99.0 | 99.03 |
| ADM | 79.2 | 79.23 |
| GLIDE | 89.2 | 89.18 |
| Wukong | 99.0 | 99.01 |
| VQDM | 95.1 | 95.07 |
| BigGAN | 91.9 | 91.88 |
| **mean ± std** | **92.3 ± 7.2** | **92.31 ± 7.19** |

AIGCB-QF96 (balanced accuracy; Table 3):

| Subset | Paper | SynthScope_official |
|---|---:|---:|
| ADM | 79.2 | 79.23 |
| DALL-E 2 | 83.7 | 83.70 |
| GLIDE | 89.2 | 89.18 |
| Midjourney | 86.1 | 86.10 |
| VQDM | 95.1 | 95.07 |
| BigGAN | 97.1 | 97.12 |
| CycleGAN | 83.2 | 83.16 |
| GauGAN | 97.6 | 97.59 |
| ProGAN | 94.1 | 94.04 |
| SDXL | 98.3 | 98.30 |
| SD v1.4 | 99.0 | 98.95 |
| SD v1.5 | 99.0 | 99.03 |
| StarGAN | 63.1 | 63.08 |
| StyleGAN | 84.5 | 84.49 |
| StyleGAN2 | 84.4 | 84.42 |
| WFR (WhichFaceIsReal) | 81.5 | 81.45 |
| Wukong | 99.0 | 99.01 |
| **mean ± std** | **89.1 ± 9.8** | **89.05 ± 9.76** |

EvalGEN (fake accuracy; Table 8). Our copy has 11,060 fakes per generator (11,059 for NOVA and OmniGen); the MSCOCO real
accuracy is 98.14.

| Subset | Paper | SynthScope_official |
|---|---:|---:|
| Flux | 91.1 | 88.54 |
| GoT | 97.8 | 97.67 |
| Infinity | 93.9 | 94.52 |
| NOVA | 99.3 | 99.45 |
| OmniGen | 99.3 | 99.33 |
| **mean ± std** | **96.3 ± 3.6** | **95.90 ± 4.57** |

Mirage-Test (Table 4: real / fake / overall accuracy). The loader pairs Anime, which has no reals, with the other
categories' reals; the paper's mean takes Anime's fake accuracy, as here.

| Subset | Paper (real / fake / overall) | SynthScope_official |
|---|---:|---:|
| Human | 86.88 / 92.63 / 89.76 | 86.88 / 92.63 / 89.76 |
| Animal | 82.57 / 83.89 / 83.23 | 82.60 / 83.89 / 83.24 |
| Object | 80.83 / 78.15 / 79.49 | 80.85 / 78.12 / 79.48 |
| Scene | 83.18 / 83.32 / 83.25 | 83.17 / 83.30 / 83.23 |
| Anime (fake accuracy) | 84.83 | 84.82 |
| **mean** | **84.1** | **84.11** |

SynthWildX (real accuracy 83.05) and WildRF:

| Subset | Paper | SynthScope_official |
|---|---:|---:|
| SynthWildX DALL-E 3 | 90.9 | 90.89 |
| SynthWildX Firefly | 88.1 | 88.04 |
| SynthWildX Midjourney | 91.1 | 91.07 |
| WildRF Facebook | 95.6 | 95.62 |
| WildRF Reddit | 93.2 | 93.20 |
| WildRF Twitter | 93.8 | 93.70 |

Synthbuster (fake accuracy, ours; MSCOCO real accuracy 98.14): DALL-E 2 94.6 · DALL-E 3 99.9 · Firefly 89.1 · GLIDE
92.1 · Midjourney v5 96.2 · SD 1.3 99.8 · SD 1.4 99.8 · SD 2 98.5 · SDXL 99.8. The paper's nine values (92.6, 95.2, 89.8,
91.3, 93.3, 95.1, 95.1, 94.5, 95.1) all equal (our fake accuracy + r) / 2 for r = 90.4 to 90.6, i.e. they are consistent
with one RAISE-1k real accuracy of about 90.5 (inferred from the digits, not measured). The reals are the difference,
not the detector.

GenImage bundle: `--dataset genimage_full` is SynthScope's 1,500-per-class test bundle, not the full split; ReMoT scores
90.30 ± 9.94 on it (tag `remot_genimage_full_jpeg96`, reference only). The paper's GI-QF96 numbers are on the full val
split (tag `remot_genimage_val100k_jpeg96`).

### Protocol and runs

* **Model and input.** `remot-vitl16.pth` as `remot.pth`, fp32, the registered eval transform (short side to 336
  bicubic, center crop 336), no test-time JPEG except the q96 on GI-QF96 and AIGCB-QF96 fakes; P(fake) = softmax[:, 1]
  thresholded at 0.5. Pillow 12.1.1, libjpeg-turbo 3.1.3.
* **Metrics.** `bench_eval`'s `acc` is the mean of per-subset balanced accuracy. The paper's
  group numbers equal it except for the fake-only subsets, which report the fake accuracy (EvalGEN, Mirage-Test Anime);
  the files' own means, `remot_evalgen` 97.02 and `remot_mirage_test` 83.97, include the MSCOCO reals and Anime's paired
  reals.
* **Files.** Result files `repro/bench_results/remot_{genimage_val100k_jpeg96, aigcdetect_jpeg96, evalgen, mirage_test,
  synthwildx, wildrf, synthbuster, genimage_full_jpeg96}.json` (per-image scores stripped to keep them small) and the
  matching lines of `repro/MASTER_RESULTS.jsonl`.
* **Commands.**

```bash
python benchmark/bench_eval.py --model remot --benchmark pergen --data <GenImage>/val_full/test --jpeg-fakes 96 --bs 64
python benchmark/bench_eval.py --model remot --dataset aigcdetect --root <AIGCDetect> --jpeg-fakes 96 --bs 64
python benchmark/bench_eval.py --model remot --dataset {evalgen,mirage_test,synthwildx,wildrf} --root <dir> --bs 64
python benchmark/bench_eval.py --model remot --dataset synthbuster --root <Synthbuster> --reals <EvalGEN>/test/Flux/0_real
```

| job | where | what |
|---|---|---|
| 305739 | IVI cn029, RTX A5000 | fidelity check, official side |
| 305759 | IVI cn029, RTX A5000 | fidelity check, SynthScope side |
| 305741 | IVI cn029, RTX A5000 | the official `main_finetune.py --eval` on SynthWildX, Mirage-Test and WildRF |
| 305760 | IVI cn029, RTX A5000 | GenImage bundle, AIGCDetect |
| 305799 | IVI cn029, RTX A5000 | SynthWildX, WildRF, EvalGEN, Mirage-Test |
| 305854 | IVI cn029, RTX A5000 | GenImage full val split (100,000 images) |
| 305935 | IVI cn029, RTX A5000 | Synthbuster with MSCOCO reals (`--reals EvalGEN/test/Flux/0_real`) |

Throughput: about 13 to 14 images/s on one RTX A5000 at fp32; the official code is as fast (about
2,540 SynthWildX images in 3 minutes).

## Caveats

* **Licence.** The ReMoT source code is Apache-2.0 (the vendored `official/` files keep it, with the LICENSE copied).
  The released **weights contain the DINOv3 parameters** and are distributed under the **DINOv3 License** (the HF card
  says `license: other`, `license_name: dinov3-license` and ships `DINOV3_LICENSE.md`: "The checkpoint includes DINOv3
  parameters and is distributed under the DINOv3 License. The ReMoT source code is licensed separately under Apache
  2.0."). Use and redistribution are allowed with the licence copy and attribution, subject to its trade-control
  restrictions. SynthScope does not mirror the checkpoint to the model zoo and does not serve ReMoT on the Space;
  `LICENSES.md` records it.
* **Training is not reproduced.** The numbers are for the released checkpoint; SynthScope_train is "—".
* **Not reproduced:** Chameleon (by request only) and Synthbuster against its RAISE-1k reals (registration form); the
  paper's eight-group average cannot be formed.
* **Data differences.** SynthWildX is the 2,539 images still online (1,239 real, 1,300 of the original 2,000 fakes); it
  reproduces the paper anyway. EvalGEN's Flux subset is 2.6 below the paper on our copy of the data.
* **GenImage.** The first row of the table is the full val split; the 1,500-per-class `genimage_full` bundle is a
  subsample (90.30 ± 9.94).
* **Input.** Only the central square of the short-side-336 image is seen; a non-square image loses its borders, and an
  image smaller than 336 pixels is up-sampled.
* **Video.** Like every SynthScope image detector, `remot` scores a video by averaging 16 frames spread over the clip,
  which is not a protocol of the paper.
* **Space.** Not served on the Hugging Face Space.

## Usage

The weights are not in the SynthScope model zoo; fetch the official checkpoint and store it unchanged as `remot.pth`:

```bash
hf download Yunncheng/ReMoT remot-vitl16.pth --revision e6d6a04 --local-dir <dir>
cp <dir>/remot-vitl16.pth $SYNTHSCOPE_CKPT_DIR/remot.pth       # the file is used as is (a symlink works too)
```

```bash
synthscope detect photo.png --model remot       # needs remot.pth (= remot-vitl16.pth) in $SYNTHSCOPE_CKPT_DIR
python benchmark/bench_eval.py --model remot --benchmark pergen --data /data/GenImage_val_full/test --jpeg-fakes 96 --bs 64
python tests/test_remot_smoke.py                 # CPU smoke test, no downloads
```
