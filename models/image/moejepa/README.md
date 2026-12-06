# MoE-JEPA (`moejepa`)

**Unifying Semantic Priors and High-Frequency Traces: Enhancing V-JEPA with Mixture-of-Experts for Robust Synthetic
Image Forensics** (Simone Teglia, Irene Amerini; AI4MFDD workshop @ ECCV 2026) —
[paper (arXiv 2609.16778)](https://arxiv.org/abs/2609.16778) · [official code](https://github.com/ALCOR-Lab-DIAG/MoE-JEPA)

A dual-branch detector for social-media images. The semantic branch is a frozen **V-JEPA 2 ViT-L** video encoder (the
image is fed as a static 4-frame clip); in its last three blocks the MLP becomes a **residual mixture of experts**: a
frozen shared expert (the pretrained MLP) plus the top 2 of 6 trained routed experts. The patch tokens are pooled by
**gated-attention MIL**, which can single out a few manipulated patches. The noise branch is a constrained **BayarConv**
high-pass layer and a small CNN; a learned per-image gate adds its feature to the semantic one. The head classifies
**real / fully synthetic / tampered** (SID-Set's three classes).

## Pipeline (official, reproduced exactly)

```
image ─ V-JEPA 2 video processor: short side 292 (bilinear), center crop 256, ImageNet normalization
      → repeated into a static 4-frame clip
      → V-JEPA 2 ViT-L (frozen); blocks 22-24: MLP = shared expert + top-2-of-6 routed experts
      → patch tokens → gated-attention MIL pooling → LayerNorm ──────────────┐
      → BayarConv → CNN → Linear(128, 1024) → LayerNorm → × gate α(semantic, noise) ─┤ +
      → Linear(1024, 3): real / fully synthetic / tampered
SynthScope P(fake) = P(fully synthetic) + P(tampered) = 1 − P(real)
```

## SynthScope adaptations

| choice | reason |
|---|---|
| `official_arch.py` = `BayarConv2d`, `NoiseStream`, `GatedAttentionPooling`, `Expert`, `MoEJEPALayer` from the official `model/model.py`, verbatim | They are the model; MIT, notice in the header. |
| `SynthScopeMoEJEPAModel` = the official `MoEJEPADeepfakeDetector` without Lightning, same attribute names | The released `moejepa_sidset.safetensors` loads key for key, unchanged (the engine now reads `.safetensors`). |
| `pretrained_prefixes` = the frozen V-JEPA 2 tensors and the shared experts | The checkpoint stores only the trained tensors (routers, routed experts, pooler, noise branch, gate, head); the rest is rebuilt from `facebook/vjepa2-vitl-fpc64-256`, as the official `load_moejepa` does. Every trained tensor loads strictly. |
| `forward` returns [real, logsumexp(fully synthetic, tampered)] | SynthScope is binary; softmax of these two logits gives exactly the official 1 − P(real). `forward_3way` keeps the official three logits. |
| `VJEPA2ImageTransform` calls the official `AutoVideoProcessor` | The pixels are the official ones exactly. |
| fp32 by default | The official test runs in bf16 autocast; both are reported below. |

## Fidelity check (identical to the official model)

The official `MoEJEPADeepfakeDetector` (`model/model.py` unchanged, built by the official `load_moejepa`; Lightning, which
the SynthScope environment does not have, stood in for by a bare `nn.Module`) and SynthScope's model on the released
checkpoint: **703/703 state-dict tensors identical**, the registry transform equal to the official `preprocess_image`
(max |diff| 0), and **identical 3-way logits** (max |diff| 0) on seven RRDataset and SynthWildX images. CPU, job 270454.

## Training (official SID-Set recipe)

`bash experiments/image/moejepa.sh` (configs `conf/trainer/image/moejepa.yaml`, `conf/model/image/moejepa_train.yaml`,
`conf/dataset/image/sidset_train.yaml`) trains the model with the official recipe (`train/train.py`, `model/model.py`).
The first run needs `DatasetConfig.prefetch=true` (it lays SID-Set's train and validation parquet shards out as images,
about 131 GB on disk). The served `moejepa` checkpoint is not affected.

| | official (`train/train.py`, `model/model.py`) | SynthScope |
|---|---|---|
| data | SID-Set train (210,000) / validation (30,000), three classes: real / fully synthetic / tampered | the same, from the Hugging Face parquet shards (`saberzl/SID_Set`) |
| train and validation transform | RandomHorizontalFlip 0.5, RandomRotation 15, ColorJitter 0.2 / 0.2 / 0.2 / 0.1, then the V-JEPA 2 video processor | the same (`moejepa_augment`) |
| trainable | routers, routed experts, pooler, noise branch, gate, head (the V-JEPA 2 backbone and shared experts are frozen) | the same |
| optimizer | AdamW lr 1e-5, weight decay 0.05, betas (0.9, 0.999) | the same |
| schedule | linear warmup over 2 epochs, then cosine to 0 at epoch 20 (HF `get_cosine_schedule_with_warmup`, per optimizer step) | timm cosine with warmup (`timm_cosine`), the same up to a one-step lag |
| batch / precision | 32 on one GPU, 20 epochs, bf16-mixed, gradient clipping 1.0, seed 9999 | 32 on one GPU (6,563 steps per epoch), 20 epochs, bf16 autocast over the whole loss computation, clipping 1.0, seed 9999 |
| loss | the training step returns the plain three-way cross-entropy | plain three-way cross-entropy |
| selection | `ModelCheckpoint(monitor="val/acc")`, `EarlyStopping(patience=3)` on three-way validation accuracy | the same: the first epoch with the highest validation accuracy over all 30,000 images, stop after 3 epochs without a strict improvement |

Deliberate choices:

- **The loss is plain three-way cross-entropy.** The official `training_step` also computes an energy loss and a
  load-balance auxiliary loss, but returns `ce_only_loss`, so neither is optimised (the paper text says CE + 0.01 x
  balance). SynthScope replicates the code, it does not "fix" it.
- **Validation uses the same random augmentation as training**, as the official code does. Selection and early stopping
  run on that noisy validation accuracy.
- **SID-Set train and validation are laid out once as an image tree** (the bytes verbatim, decoded with the Hugging Face
  `datasets` EXIF handling) and read from disk after that.
  Training decodes like HF `datasets` (EXIF orientation applied); the test-set evaluation reads the files with PIL
  without EXIF transposition, as SynthScope's other loaders do.
- **bf16 autocast covers the whole loss computation** (`TrainerConfig.autocast_loss`), as Lightning's `bf16-mixed` does.
- **One fixed seed (9999) and one run.** No seed variance was measured.

### SynthScope-trained checkpoint: does the recipe reproduce the paper?

Run: job 306867 on one RTX A5000, code 31d4630, `bash experiments/image/moejepa.sh` with the defaults (about 25 hours on a
shared node; a 3-epoch smoke run on 2,000 images per class used a peak of 16.5 GiB at about 51 images per second). All
20 epochs ran: early stopping never triggered, because the validation accuracy kept reaching new bests until epoch 17.
Three-way validation accuracy per epoch (0-based): 0.8764, 0.9417, 0.9615, 0.9597, 0.9688, 0.9730, 0.9719, 0.9670, 0.9758,
0.9766, 0.9768, 0.9776, 0.9786, 0.9790, 0.9772, 0.9786, 0.9794, 0.9796, 0.9791, 0.9789. Epoch 17 is selected (97.96).
It is exported with `python -m models.image.moejepa.export --epoch 17 --global-step 118134` to the release format:
116 tensors (154.5M parameters), the released key set. (The released checkpoint's own metadata says epoch 14, global
step 98445.)

Protocol: SID-Set test split (60,000 images), the paper's Table 1 metrics, bf16 autocast as the official `test.py`
(the verdict uses bf16); evaluation job 308201. The repo tolerance is acc >= paper - 2.0 (`repro/RESULTS_SUMMARY.md`).
The total is 96.52 in bf16 (+0.98 over the paper's 95.54) and 96.56 in fp32 (+1.02), both above the paper and within 0.2
of the released checkpoint (96.37 bf16 / 96.38 fp32).

| SID-Set test (accuracy / F1) | Paper | SynthScope_official | SynthScope_train |
|---|---|---|---|
| Real | 91.61 / 93.06 | 94.59 / 94.62 | 94.67 / 94.84 |
| Fully synthetic | 99.98 / 99.67 | 99.95 / 99.74 | 99.95 / 99.72 |
| Tampered | 95.12 / 93.50 | 94.58 / 94.74 | 94.94 / 94.99 |
| **Total** | 95.54 / 94.21 | 96.37 / 96.37 | **96.52 / 96.52** |

fp32 totals: released 96.38, trained 96.56. **Reproduced**: the total is +0.98 over the paper and +0.15 over the
released checkpoint, and every class is within 0.4 of the released checkpoint. (The paper's real class is 3 points
lower than both the release and ours, as already noted for the release.)

Robustness check, every test image JPEG-compressed at quality 95 (`--degrade jpeg95`), three-way total accuracy / F1
(bf16):

| | total | real | fully synthetic | tampered |
|---|---|---|---|---|
| SynthScope_official, clean | 96.37 / 96.37 | 94.59 | 99.95 | 94.58 |
| SynthScope_official, JPEG 95 | 96.47 / 96.47 | 95.02 | 99.94 | 94.46 |
| SynthScope_train, clean | 96.52 / 96.52 | 94.67 | 99.95 | 94.94 |
| SynthScope_train, JPEG 95 | 96.49 / 96.49 | 94.73 | 99.91 | 94.84 |

In bf16 the total moves by -0.03 (trained) and +0.10 (released); in fp32 the totals are 96.42 (released) and 96.47
(trained). Both checkpoints are stable under JPEG-95 recompression (total within 0.1).

Binary SID-Set (`bench_eval --dataset sidset`, P(fake) = 1 - P(real), threshold 0.5; balanced accuracy / mAP / AUROC):

| | clean | JPEG 95 |
|---|---|---|
| SynthScope_official | 95.96 / 99.47 / 99.41 | 96.05 / 99.47 / 99.40 |
| SynthScope_train | 96.14 / 99.51 / 99.45 | 96.06 / 99.50 / 99.44 |

Reference sets (not in the paper; balanced accuracy / mAP / AUROC), released checkpoint -> trained:

| Benchmark | SynthScope_official | SynthScope_train |
|---|---|---|
| SynthWildX | 73.66 / 83.81 / 80.35 | 70.97 / 81.19 / 76.84 |
| WildRF | 68.19 / 77.06 / 73.50 | 68.46 / 76.58 / 73.05 |
| BFree-Online | 57.99 / 91.79 / 85.22 | 70.26 / 93.83 / 86.94 |
| EvalGEN | 70.85 / 92.77 / 86.43 | 71.71 / 94.02 / 87.93 |
| RealChain | 66.39 / 71.74 / 73.22 | 64.27 / 69.98 / 71.27 |
| RRDataset | 59.67 / 65.09 / 64.17 | 58.98 / 64.10 / 61.93 |

The trained model matches the release in domain and is mixed in the wild: it is 2.7 points lower on SynthWildX and
2.1 lower on RealChain, and 12.3 higher on BFree-Online (it finds more of its fakes at the 0.5 threshold, 41.3 against
16.7 fake recall). Results: `repro/bench_results/moejepa_trained_*.json`, `moejepa_sidset_3way_jpeg95.json`,
`moejepa_sidset_jpeg95.json`. Trained weights are not uploaded.

## Results

Paper metric (Table 1): three-way accuracy per class (the official ``test.py`` logs each class's recall as its
"Acc"), per-class F1, overall accuracy and macro F1, on the SID-Set test split (60,000 images, 20,000 per class).
`repro/official_evals/moejepa_sidset_eval.py` runs SynthScope's model, identical to the official one, with these
metrics, in bf16 autocast as the official test and in fp32 (job 270455).

| SID-Set test (accuracy / F1) | Paper | SynthScope_official (bf16) | SynthScope_official (fp32) | SynthScope_train (bf16) |
|---|---|---|---|---|
| Real | 91.61 / 93.06 | 94.59 / 94.62 | 94.59 / 94.64 | 94.67 / 94.84 |
| Fully synthetic | 99.98 / 99.67 | 99.95 / 99.74 | 99.97 / 99.73 | 99.95 / 99.72 |
| Tampered | 95.12 / 93.50 | 94.58 / 94.74 | 94.58 / 94.76 | 94.94 / 94.99 |
| **Total** | 95.54 / 94.21 | **96.37 / 96.37** | 96.38 / 96.38 | **96.52 / 96.52** |

SynthScope_train is a checkpoint we trained with the official recipe (next section; fp32 total 96.56).

- **Reproduced**: the released checkpoint is 0.8 points above the paper's overall accuracy; the classes shift a little
  (real +3.0, tampered −0.5), as expected if the release is not exactly the checkpoint behind Table 1. The paper's
  "Total F1" (94.21) is not the mean of its own per-class F1s (95.41), so the F1 comparison is approximate.
- The paper's RRDataset table (Table 2, 84.11 overall) uses a different model, pre-trained on GenImage SD v1.4 +
  ImageNet and fine-tuned on RRDataset's training split, which is not released: **missing**.

Binary detection in SynthScope (P(fake) = 1 − P(real), threshold 0.5; balanced accuracy, AP, AUROC):

| Benchmark | Status | mAP | AUROC | Acc | Notes |
|---|---|---|---|---|---|
| SID-Set (fully synthetic / tampered vs real) | in-domain | 99.47 (train 99.51) | 99.41 (99.45) | 95.96 (96.14) | fully synthetic 99.99 AP, tampered 98.95 (train 99.99, 99.03) |
| SynthWildX | reference | 83.81 (81.19) | 80.35 (76.84) | 73.66 (70.97) | DALL-E 3 80.2, Firefly 66.4, Midjourney 74.4 acc |
| WildRF | reference | 77.06 (76.58) | 73.50 (73.05) | 68.19 (68.46) | Facebook 71.3, Reddit 63.5, Twitter 69.9 |
| BFree-Online | reference | 91.79 (93.83) | 85.22 (86.94) | 57.99 (70.26) | real 99.3, fake 16.7 at 0.5 (train: real 99.3, fake 41.3) |
| EvalGEN | reference | 92.77 (94.02) | 86.43 (87.93) | 70.85 (71.71) | fake accuracy 90.8 (the EvalGEN metric); MSCOCO reals 50.9 |
| RealChain | reference | 71.74 (69.98) | 73.22 (71.27) | 66.39 (64.27) | FLUX.1 88.7; image-to-image 46.9 |
| RRDataset | reference | 65.09 (64.10) | 64.17 (61.93) | 59.67 (58.98) | original 72.4, transfer 55.8, re-digitized 50.8 (paper's own RRDataset model not released) |

The numbers in brackets are SynthScope_train; the Notes column is for the released checkpoint unless it says train.

Trained only on SID-Set, the released model is excellent in domain and moderate in the wild; it flags COCO photos
often (EvalGEN reals) and misses most re-digitized fakes. The checkpoint we trained behaves the same way. Results:
`repro/bench_results/moejepa_*.json` (released) and `moejepa_trained_*.json` (trained).

## Usage

```bash
synthscope detect path/to/image.jpg -m moejepa
python repro/official_evals/moejepa_sidset_eval.py --root <SIDSet>          # the paper's 3-way SID-Set table
python benchmark/bench_eval.py --model moejepa --dataset sidset --tag moejepa_sidset
```

`--dataset sidset` downloads SID-Set's test split (one 36.5 GB zip from the SIDA authors' Google Drive; the train and
validation splits are on Hugging Face `saberzl/SID_Set`) and lays it out as two binary groups,
`full_synthetic/{0_real,1_fake}` and `tampered/{0_real,1_fake}`, sharing the 20,000 reals.

## License

The MoE-JEPA code and checkpoint are released under the MIT license. V-JEPA 2 (`facebook/vjepa2-vitl-fpc64-256`) is
MIT. SID-Set is CC BY 4.0.
