# SynthScope capabilities (orientation for an agent building a new detector)

SynthScope is a **reproduction + benchmarking library for AI-generated *image and video* detection**. It
hosts many published detectors behind one interface, reproduces each on its own benchmark, and
serves a web UI + a Python/CLI API. Read this before adding a method, then follow
[`docs/ADD_DETECTOR.md`](ADD_DETECTOR.md) for the exact checklist.

> Environment: everything runs in the **`SynthScope` conda env** —
> `/home/ssalehi/miniconda3/bin/conda run -n SynthScope <cmd>`. Config is **Hydra** (`conf/`).

---

## 1. What's already integrated

`synthscope.list_models()` / `from synthscope.api import list_specs` give the current set (44 registry keys on
2026-11-20: 33 image, 11 video; the table groups related keys such as the OmniAID, PROBE and Effort variants). Each is an `SynthScope<Name>Model` with a
matching `conf/model/<modality>/<key>.yaml`, a `trainer.py._build_model` branch, an
`interface/backend/registry.py` `ModelSpec`, a per-model `README.md`, and a `tests/test_<k>_smoke.py`. The one exception is
the VLM kind (`predict_kind="vlm"`: `veritaspp`, `adb_vlm`, `fakevlm`): an inference-only released model with no training path, so it has no
`SynthScope<Name>Model`, no `conf/model` yaml and no trainer branch; it is a `ModelSpec` carrying a `VLMConfig`
(`models/vlm/vlm.py`, `models/image/veritaspp/veritaspp.py`, `models/image/adb_vlm/adb_vlm.py`, `models/image/fakevlm/fakevlm.py`), served by `SynthScopeVLM`.
The agent kind (`predict_kind="video_agent"`: `wevis`) is the other exception: the official agent code runs unmodified in its own
process (`models/video/wevis/runner.py`, pinned transformers 5.23 / PaddleOCR runtime on `$SYNTHSCOPE_WEVIS_PYTHONPATH`); the
`ModelSpec` carries a `WeVisConfig` (`agent=`) and the engine talks to the runner through `WeVisRunner` (`models/video/wevis/wevis.py`).
The fusion kind (`predict_kind="fusion"`: `adb_full`) has no model or weights of its own: its `ModelSpec` carries a
`FusionConfig` (`fusion=`, `models/image/adb_full/adb_full.py`) naming two registered detectors (`adb_vlm`, `dda`) and the
official decision rule; the engine scores both and fuses them (`Engine.fusion_score`).

| key | modality | predict_kind | weights | interp map | method |
|---|---|---|---|---|---|
| `clip` | image | ce | synthscope | – | UnivFD / CLIP linear probe |
| `cnn` | image | ce | synthscope | – | CNNDetection (ResNet-50) |
| `dinov2`,`dinov3`,`adapted_dino` | image | ce | synthscope | – | DINO probes / adapter-tuned |
| `npr` | image | bce_npr | official | npr_residual | Neighboring-Pixel Relationships |
| `safe` | image | ce | synthscope | safe_hf | High-freq DWT artifacts |
| `aide` | image | ce | official | aide_dct | ConvNeXt-XXL + DCT/SRM (native-res 5-view) |
| `fat_former` | image | ce | official | – | Forgery-aware adaptive transformer (CLIP) |
| `spai` | image | bce | synthscope* | spai_patch | Spectral, any-resolution (MFM ViT-B/16) |
| `co_spy` | image | bce | synthscope* | – | Semantic + artifact fusion (SigLIP + SD-VAE) |
| `pgc` | image | bce | official | pgc_peak | LoRA-DINOv2 + YCbCr residual, peak-guided |
| `cure` | image | ce | official | – | Frozen PE-Core L/14 + Q/V LoRA + source-response subspace (mixing-ratio regression) |
| `d3qe` | image | bce | official | – | LlamaGen VQ quantization error + transformer (codebook-frequency bias zero in the released weights) + CLIP ViT-L/14 (autoregressive images) |
| `omniaid` (+ `omniaid_v1`, `omniaid_genimage`) | image | ce | official | – | Hybrid MoE on CLIP ViT-L/14@336: routed semantic experts + an always-on artifact expert |
| `dda` | image | bce | official | – | DINOv2 ViT-L/14 + LoRA, pixel- and frequency-aligned training data (center-crop 336) |
| `bfree` | image | bce | official | – | DINOv2 ViT-B/14 + registers, bias-free training data; five 504 crops at native resolution |
| `mirror` | image | ce | official | – | Frozen DINOv3 ViT-H+/16 + LoRA + memory bank (seeded default initialization in the released checkpoint): reconstruction of an "ideal reference" (center-crop 224, JPEG q96 for PNG/BMP/TIFF) |
| `vina` | image | bce | official | – | DINOv3 ViT-L/16 + linear head trained on images and video frames together (short side 256, center-crop 256) |
| `remot` | image | ce | official | – | Frozen DINOv3 ViT-L/16 reading RGB + wavelet (DWT) views with staged joint attention, fusion query + linear head (3,074 trainable parameters; short side 336, center-crop 336) |
| `probe`, `probe_resnet` | image | bce | official | – | PROBE: DINOv2 ViT-L/14 + registers (`probe`, patches of 336) or ResNet-50 (`probe_resnet`, patches of 224), single-logit head; the score is the mean logit of the image's non-overlapping patches at native resolution |
| `ns_net` | image | bce | official | – | NS-Net: CLIP ViT-L/14 + LoRA on a Patch-Selection image (24 lowest + 25 highest spectral-entropy 32×32 patches), features projected onto the null space of the BLIP captions' CLIP text embeddings (built per batch), linear head |
| `veritaspp` | image | vlm | official | – | Veritas++: Qwen3-VL-8B that writes a rationale and answers `<answer> real/fake </answer>` (official weights, inference only, still images one at a time; the verdict is the parsed answer, P(fake) the fake-minus-real logit at the answer token; 17.5 GB folder, not in the zoo or on the Space). First member of the VLM kind (`models/vlm/`, a family adapter: see `docs/ADD_DETECTOR.md`) |
| `adb_vlm` | image | vlm | official | – | Align, Don't Blend, VLM branch alone (the full method is `adb_full`): Qwen2.5-VL-7B-Instruct + the authors' LoRA (unmerged, on a local base folder) writes a short rationale and answers "This is an authentic / AI-generated image." (official adapter and the ms-swift request of `predict.py` @ cf168db: the task prompt as the user message, plain RGB, ≤ 1,210,000 px resize to multiples of 28, greedy, repetition penalty 1.0, an unparsed answer Real; P(fake) the raw AI-minus-authentic logit at the answer token). Apache-2.0; not mirrored to the zoo, not on the Space (a 7B VLM needs a GPU) |
| `adb_full` | image | fusion | official | – | Align, Don't Blend, full method: `adb_vlm` OR `dda` (the released DDA checkpoint is the paper's pixel expert), the official rule of `predict.py` @ cf168db (the VLM's verdict, Real when unparsed, OR DDA P(fake) >= 0.5); P(fake) = max(the VLM's P(fake) clamped to its verdict's side of 0.5, DDA's), >= 0.5 exactly when the official decision is fake; no weights of its own, not on the Space |
| `fakevlm` | image | vlm | official | – | FakeVLM: LLaVA-1.5-7B fine-tuned on FakeClue answers "This is a real / fake image." and explains the artifacts (official weights + the llava-hf a272c74 processor folder, inference only, still images one at a time; the official raw prompt, transformers 4.45.2's CLIP resize + 336 centre crop and 1,599-position padding ported to transformers 5, greedy 256 tokens, the official eval.py parse; P(fake) the raw fake-minus-real logit at the first verdict word). GenImage is in its training data. No licence (Llama 2-licensed base): not in the zoo or on the Space |
| `moejepa` | image | ce | official | – | Frozen V-JEPA 2 ViT-L + residual MoE + gated-attention MIL + BayarConv noise branch (3-way head) |
| `effort` (+ `effort_chameleon`) | image | ce | official | – | CLIP ViT-L/14 + SVD-residual attention (orthogonal subspace decomposition) |
| `ltf` | image | ce | official | – | Native-resolution 224 tiles + global view, frozen CLIP ViT-L/14, hierarchical MIL + gated fusion (evaluation only) |
| `vib_net` | image | vib | synthscope | – | Variational information bottleneck on frozen CLIP ViT-L/14 (trained in SynthScope; reproduces the paper) |
| `vib_net_official` | image | vib | official | – | The same model with the official architecture and test transform (center-crop 224); loads the released checkpoints or a SynthScope-trained one |
| `d3` | video | video | training-free | – | Disentangled detail dynamics (X-CLIP) |
| `split` | video | video | training-free | – | Temporal roughness x spatial patch-level motion incoherence (X-CLIP) |
| `restrav` | video | video | synthscope | – | Representation-trajectory geometry (DINOv2) |
| `stall` | video | video | training-free | – | Spatio-temporal whitened log-likelihoods (DINOv3) |
| `waverep` (+ `waverep_g4`) | video | video | official | – | DINOv2 ViT-B/14 + registers fine-tuned frame by frame with a wavelet-band augmentation; the first 64 frames (OpenCV), center 504 crop, sigmoid of the mean frame logit (`waverep` = trained on one generator, `waverep_g4` on four) |
| `nsg_vd` (+ `nsg_vd_pika`, `nsg_vd_unbalance`) | video | video | official | – | Normalized spatiotemporal gradient of 8 ffmpeg-selected frames from a pre-trained 256x256 diffusion model, a deep-kernel MMD against 100 MSR-VTT reference videos (their features are a file built locally by `build_reference.py`, not distributed), fake iff the statistic is above 1 (needs ffmpeg 4.2 and two extra files, `aux_files`: the 2.2 GB diffusion model and the 482 MB reference) |
| `wevis` | video | video_agent | official | – | WeVisForensics: a Qwen3.5-4B investigator (LoRA) on a 1 fps overview calls up to four inspector LoRAs (visual appearance, physical consistency, common sense on a time window; OCR with PP-OCRv5 on a frame) and answers real / fake; the official code and adapters run unmodified, greedy, audio off, in a separate process; P(fake) the fake-minus-real logit at the final verdict token, read during generation; about 41 s and 22 GB per video. Apache-2.0, not in the zoo or on the Space |
| `vina_video` | video | video | official | – | The `vina` model with the paper's video protocol: ffmpeg 2 fps JPEG frames, the central frame, sigmoid of the mean logit (needs ffmpeg) |

`*` served via official weights remapped into the SynthScope class. **`predict_kind`** sets the score
convention the engine applies to `forward()` logits: `ce`→`softmax[:,1]`, `bce`→`sigmoid`,
`bce_npr` (NPR residual transform then sigmoid), `vib` (tuple out), `video` (clip in), `vlm` (a vision-language model generates a rationale and a verdict; no `forward()` logits, scored through `Engine.vlm_score`).

---

## 2. The detector contract (what a new method must implement)

`models/<modality>/<key>/<key>.py`:
```python
class SynthScope<Name>Model(nn.Module):
    def __init__(self, config: DictConfig): ...        # build arch from config.ModelConfig
    def forward(self, images) -> logits: ...           # RAW logits, not probs; model-specific
                                                       # preprocessing (residual/DWT/DCT) goes INSIDE forward
    def compute_loss(self, batch) -> {"loss", "outputs"}  # outputs = [N,2] real/fake logits, used by training
```
Repo rule: **all imports + helper classes at module top level** (no nested defs/imports). Vendor the
official arch pieces verbatim where possible and document deviations in the per-model README.

To wire it in: `conf/model/<modality>/<key>.yaml` (`model_type: <key>`), a branch in
`trainer.py._build_model` (dispatches on `model_type`), and a `ModelSpec` in the interface registry
(see `ADD_DETECTOR.md`). The web engine (`interface/backend/engine.py`) lazy-imports by `model_type`.

---

## 3. Training infrastructure

- **`trainer.py`** (`SynthScopeModelTrainer`) + **`main.py`** entrypoint; Hydra config in `conf/config.yaml`
  with groups `model/`, `dataset/`, `trainer/`. Multi-GPU via 🤗 `accelerate` (`accelerate_config.yaml`).
- **`dataset.py`** — image/video dataset loaders; `_decode_rgb` feeds uint8 `[3,H,W]` tensors;
  `sample_video_frames(..., edge_crop=)` for video.
- **`transformations.py`** — composable named transforms / augmentations: `resize_{224,256,336,512}`,
  `resize_short_{256,384,448}`, `center_crop_{224,256,336,384,448}`, `random_crop_*`, `pad_random_crop_224`
  (PGC), `gaussian_blur`, `jpeg_compression`, `random_horizontal/vertical_flip`, `random_rotation_180`,
  `color_jitter_safe`, `to_tensor`/`to_dtype`. Each model config names its pipelines (`eval_transform_list`,
  `train_transform_list`, optional `val_transform_list` / `test_transform_list`); the web registry builds
  `ModelSpec.transform` from `eval_transform_list`. **Eval-transform fidelity is critical** — artifact/
  low-level detectors (SAFE/AIDE/SPAI/PGC/NPR) are wrecked by a wrong resize; match the official eval
  exactly (see `repro/investigate/pgc_gap_investigation.md` and the SAFE crop-not-resize lesson).
- **`metrics.py`** — torchmetrics binary `Accuracy` (real/fake), `AveragePrecision` (AP),
  `AUROC`. Threshold-free AP/AUROC are the headline metrics (esp. video, where per-gen real:fake
  ratios make mAP degenerate — prefer AUROC there).

---

## 4. Evaluation / benchmarking

- **Image** (a `vlm` detector is scored one image at a time, greedy, with `--vlm-cache DIR` to resume; see `models/image/veritaspp/README.md`, `models/image/adb_vlm/README.md` and `models/image/fakevlm/README.md`): `benchmark/bench_eval.py --model <k> --benchmark {forensynths|ufd|pergen|pool} --data <root> [--ckpt <pth>] [--native-res] --tag <t>`. Auto-discovers `<gen>/{0_real,1_fake}` (or `{ai,nature}`, shared-reals) layouts; prints per-generator acc/AP/AUROC + mean; writes `repro/bench_results/<tag>.json`.
- **Video**: `benchmark/bench_eval_video.py --model {d3|split|restrav|stall|vina_video|waverep|waverep_g4|nsg_vd|nsg_vd_pika|nsg_vd_unbalance|wevis} --dataset NAME` (auto-download) or `--benchmark {genvideo|fakeonly|pergen} --data DIR`. The agent (`wevis`): accuracy from its verdict, AUROC from the verdict-token logit, OOM / tool-error / runner retries (`--agent-*-retries`), per-video records and a pooled one-row-per-clip block (`--per-video`); see `models/video/wevis/README.md` and `repro/video_agent_bench/`.
- `--ckpt` overrides the registry checkpoint (for official-vs-SynthScope side-by-side).
- `--model-config NAME` (needs `--ckpt`) scores that checkpoint with `conf/model/NAME.yaml` instead of the served model config, keeping the registry's other overrides (e.g. `image/effort_ufd`: a training recipe with its own test preprocessing).
- `benchmark/aggregate_results.py`, `leaderboard.py`, `evaluate.py`, `schema.json` aggregate runs.
- Results live in `repro/`: `RESULTS_SUMMARY.md` (read first), `AGGREGATED_BENCHMARK.md`,
  `BENCHMARK_COVERAGE_MATRIX.md`, `REPRODUCED_MODELS_BENCHMARKS.md`, `repro/bench_results/*.json`,
  and per-method deep-dives in `repro/investigate/`.

---

## 5. Datasets (explorer registry: `interface/backend/datasets.py`, `DATASET_DEFS`)

Known image sets: `cnndetection` (ForenSynths/ProGAN), `genimage`, `genimage_full` (8-gen),
`universialfakedetection` (Ojha UFD), `aigibench`, `synthbuster`, `ditfake`, `diffusionforensics`,
`diffusion1kstep`, `aigcdetect`, `commgen15`, `realchain`, `evalgen`, `synthwildx`, `wildrf`, `bfree_online`, `rrdataset`, `mirage_test`, `arforensics`, `cospy`/`cospy_subset`, `spai_ldm`, `freqnetdetection`.
Video: `genvideo_val`, `genvideo`, `videophy`, `vidprom`, `genbuster`, `genbuster_pp`, `restrav_data`, `evalcrafter`, `genvidbench`, `videofeedback`, `comgenvid`.

Each `DatasetDef` lists candidate roots; **`_resolve_root` is node-portable** — it remaps the configured
`/hddstore` path onto whatever scratch mount exists (`/hddstore`↔`/ssdstore`↔`/nvmestore`), overridable
with `SYNTHSCOPE_DATA_PREFIXES`. Labels are inferred from path tokens (`0_real`/`nature`→real,
`1_fake`/`ai`→fake). **Not every dataset is physically present on every node** — data is node-local
scratch; check what's staged (e.g. CNNDetection, GenImage, GenImage_full are on cn029 `/ssdstore`).

---

## 6. The `synthscope` package (Python + CLI)

```python
import synthscope
det = synthscope.load("pgc")                  # or load(key, checkpoint=PATH, device=...)
det.predict("img.png")                  # -> {fake_probability, verdict, confidence, interpret_map, ...}
synthscope.list_models(); synthscope.available_models()   # registered / weights-present
```
CLI: `synthscope list`, `synthscope detect <file> --model <k>`, `synthscope pull <k>` (fetch weights from the HF model
zoo), `synthscope push` (maintainer). Weights resolve under **`$SYNTHSCOPE_CKPT_DIR`** (default
`/hddstore/ssalehi/SynthScope/checkpoints`; override per node) or are auto-downloaded.

---

## 7. Web interface (`interface/`, FastAPI + uvicorn)

`bash interface/run_backend.sh` (`SYNTHSCOPE_PORT`, `SYNTHSCOPE_HOST`). Serves `frontend/dist` if built, else the
no-build `static/index.html`. Endpoints (`interface/backend/app.py`): `/api/models`, `/api/predict`
(image/video, lazy model load + LRU), `/api/datasets[.../sample]`, `/api/predict_dataset`,
`/api/score_batch`, `/api/leaderboard`, `/api/generator_benchmarks`, and a **SOTA-vs-detector** demo
(`/api/sota/{generators,real_image,compare}`) that generates an image from a prompt (`generators.py`,
API-keyed SOTA generators incl. local Ideogram) and scores real vs generated across detectors.
On-cluster launch scripts: `repro/webui_cn029_serve.sbatch` (GPU on free cees node, checkpoints staged
to `/ssdstore`), `repro/webui_cn023_cpu.sbatch`. Reach it via SSH tunnel through the `ivi-h1` login host.

### Interpretability maps
The engine returns a per-detector artifact map for the 5 native-signal detectors (`spec.interpret`):
`safe_hf` (DWT high-freq band), `npr_residual` (pixel residual), `pgc_peak` (peak-guided residual
score), `aide_dct` (native-res DCT patch energy), `spai_patch` (per-patch spectral fake-evidence). Each
yields **`interpret_map`** (bare jet heatmap) **+ `interpret_overlay`** (heatmap blended on the input,
transform-aligned). A new method exposes one by setting `interpret="<kind>"` on its `ModelSpec` and
adding a branch in `engine._interpret_map` that produces a 2-D saliency tensor.

---

## 8. New detectors & repo hygiene

New detectors are integrated **on a `detector/<key>` branch and pushed for review — never auto-merged to `main`**
(see [ADD_DETECTOR.md](ADD_DETECTOR.md)). Never commit weights (`*.pth`), `.env`, or caches.

---

## 9. Cluster cheat-sheet (IvI SLURM)

- **cn023** (`quva`/`quvausers`, A6000) holds all detector checkpoints + most datasets on node-local
  **`/hddstore`**; GPUs are often booked for days. `SYNTHSCOPE_CKPT_DIR=/hddstore/ssalehi/SynthScope/checkpoints`.
- **cees** (`ceesusers`: cn029 etc., a5000, free) and **cees6000** (cn030/31, rtx6000) use node-local
  `/ssdstore` / `/nvmestore`. To run there, stage checkpoints/data from cn023 (`rsync -aL`, dereference
  the symlinks) — note `pam_slurm_adopt` only allows ssh to a node where you hold an active job.
- `/ivi/zfs/...` is the shared home (24 GiB user quota — don't park big checkpoints there);
  HF cache is shared at `/ivi/.../SynthScope/.cache_shared/hf` (`HF_HOME`). DINOv3 weights gated, under
  `dinov3_checkpoints/` (`DINO_V3_WEIGHTS`); SPAI MFM backbone via `SYNTHSCOPE_MFM_CKPT`.

---

## 10. Starting a new method — TL;DR

1. Confirm it passes both rules (public repo + strong results). Read `ADD_DETECTOR.md`.
2. `git checkout -b detector/<key>`; add the 5 files (model, conf, trainer dispatch, registry ModelSpec, README) + smoke test.
3. **Match the official eval transform exactly** in the model config's `eval_transform_list` (resize vs crop, norm) — this is the #1 silent-failure source.
4. Reproduce on the paper's benchmark with official weights via `bench_eval.py --ckpt`; fix `remap_<k>` for key mismatches; record per-gen AP/AUROC in the Paper/SynthScope_official/SynthScope_train schema.
5. (Optional) add an interpretability map. Push the branch; do **not** merge to `main`.
