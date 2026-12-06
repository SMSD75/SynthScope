# SynthScope — AI-Generated Image & Video Detection

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![CI](https://github.com/SMSD75/SynthScope/actions/workflows/ci.yml/badge.svg)](https://github.com/SMSD75/SynthScope/actions/workflows/ci.yml)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](CONTRIBUTING.md)

🔎 **Check whether an image or video is AI-generated, and see how well 32 published detectors (plus 3 DINO baselines) hold up against today's generators.**
Try it in the browser 🌐, call it from Python 🐍, or reproduce the papers' results 📊 — with the benchmark datasets **downloaded and organized for you**.
SynthScope also keeps 📚 **[Awesome AI-Generated Image and Video Detection](docs/CONFERENCE_PAPERS.md)**, a curated and verified list of top-tier conference and journal papers, grouped by venue and updated monthly.

<p align="center">
  <a href="#-web-demo"><b>🌐 Web demo</b></a> ·
  <a href="#-install">📦 Install</a> ·
  <a href="#-python-and-command-line">🐍 Python &amp; CLI</a> ·
  <a href="#-detectors">🔍 Detectors</a> ·
  <a href="#-benchmarks">📊 Benchmarks</a> ·
  <a href="#-train-your-own">🏋️ Train</a> ·
  <a href="#-awesome-ai-generated-image-and-video-detection">📚 Awesome list</a> ·
  <a href="#-contributing-and-license">🤝 Contributing</a>
</p>

---

## 🌐 Web demo

A browser app for trying the detectors without writing code. The detectors always run on your own machine.

| Tab | What you do there |
| --- | --- |
| **Detect** | Upload an image or video, pick a detector, and get a verdict with a probability. The page shows the image *as the detector sees it* (after that detector's own preprocessing, with a short explanation) and, for some detectors, a heatmap of where it looked. |
| **Test a generator** | Take a real photo and let a current image generator make a new image from it: either **re-create** it from a written description of your photo (every pixel is synthesized) or **edit** your photo. Then see which detectors catch the result. Generate once, then add or remove detectors freely: they all score the same image. A similarity score warns you when a result is just a lightly edited copy of your photo. |
| **Browse datasets** | Click through samples of the benchmark datasets and see a detector's score on each. Score a whole batch and tune the decision threshold. |
| **Leaderboard** | Every method on every benchmark it reports: the paper's number, our own retrained checkpoint, and the authors' official weights. |
| **Generator benchmarks** | How each detector does against specific modern generators, ranked by AUROC. |
| **Awesome papers** | Browse [Awesome AI-Generated Image and Video Detection](docs/CONFERENCE_PAPERS.md), the curated list of top-tier conference and journal papers on AI-generated image and video detection, filtered by text, venue, year or tag. |

<p align="center">
  <img src="docs/images/generator.jpg" width="49%" alt="Test a generator: a real photo, the image FLUX.2 klein made from it, and four detectors scoring both"/>
  <img src="docs/images/detect.jpg" width="49%" alt="Detect: verdict, what the detector sees after its own preprocessing, and a heatmap of where it looked"/>
</p>
<p align="center"><sub><b>Left:</b> <i>Test a generator</i>, where your photo is described in words, FLUX.2 klein creates a new image from that description, and four detectors score both.
<b>Right:</b> <i>Detect</i>, with the verdict, the image as the detector sees it, and a heatmap.</sub></p>

<details>
<summary><b>More screenshots</b>: Browse datasets, Leaderboard, Generator benchmarks</summary>

<img src="docs/images/datasets.jpg" alt="Browse datasets: a grid of real and fake samples with the detector's score on the selected one"/>
<img src="docs/images/leaderboard.jpg" alt="Leaderboard: every method on every benchmark, paper vs retrained vs official weights"/>
<img src="docs/images/genbench.jpg" alt="Generator benchmarks: detectors ranked against a modern generator"/>

</details>

### 🔌 Connect your own generators

The *Test a generator* tab creates the AI-generated images that the detectors are tested on, and you choose which generator makes them.
Hosted services (Nano Banana, GPT Image, Grok, FLUX.1) work once you add your own API key; the open-weight models run on your own GPU and need no key.

To add a key, copy `.env.example` to `.env`, paste the keys you have, and restart the page. A generator without a key is greyed out in the
dropdown, so you only need the ones you want to use.

| Generator | How to connect | Modes |
| --- | --- | --- |
| **Nano Banana** (Gemini 2.5 Flash Image) | `GEMINI_API_KEY` ([get a key](https://aistudio.google.com/apikey)) | re-create, edit |
| **GPT Image** (`gpt-image-1`) | `OPENAI_API_KEY` ([get a key](https://platform.openai.com/api-keys)) | re-create, edit |
| **Grok** (`grok-2-image`) | `XAI_API_KEY` ([get a key](https://console.x.ai)) | re-create |
| **FLUX.1** (via fal.ai) | `FAL_KEY` ([get a key](https://fal.ai/dashboard/keys)) | re-create, edit |
| **Open-weight, runs locally** (no API key): Ideogram 4.0, FLUX.2 [klein] 4B and 9B, FLUX.1 Kontext, Qwen-Image-2.1 | a 24 GB GPU, plus `HF_TOKEN` once to download gated weights; setup in [interface/README.md](interface/README.md) | re-create, edit (Kontext: edit only; Ideogram: re-create only) |

Hosted generators send your source photo or its description to that provider. The local models keep everything on your machine.
Missing your favorite generator? Adding one takes a small function and one registry entry in
[`interface/backend/generators.py`](interface/backend/generators.py).

**🚀 Run it**

```bash
pip install -e ".[web]"                            # or: pip install -r interface/requirements.txt
export SYNTHSCOPE_CKPT_DIR=/path/to/checkpoints    # one <detector key>.pth per detector (see below)
bash interface/run_backend.sh                      # serves http://localhost:8000
```

Each detector needs its weights as `<key>.pth` in `SYNTHSCOPE_CKPT_DIR` (for example `cure.pth`, `npr.pth`); every model's
`README.md` under [models/](models/) says where the authors publish theirs. Detectors without weights are greyed out on the page,
and the training-free ones (D3, SPLIT, STALL) need none. Setup details and the local-generator setup are in
[interface/README.md](interface/README.md).
Prefer something lighter? The [Colab quickstart](notebooks/synthscope_quickstart.ipynb) installs SynthScope, downloads the
official CuRe weights and checks an image of yours in a few cells. There is also a small [Gradio demo](demo/)
(`pip install -e ".[demo]" && python demo/app.py`).

---

## 📦 Install

```bash
git clone https://github.com/SMSD75/SynthScope.git
cd SynthScope
pip install -e .                 # editable install
# extras:  ".[web]" web demo · ".[train]" wandb + dataset download · ".[dev]" contributor tooling
```

Install the [PyTorch](https://pytorch.org) build that matches your CUDA. A couple of detectors
(`clip`, `fat_former`) also need OpenAI CLIP: `pip install git+https://github.com/openai/CLIP.git`.
See [LICENSES.md](LICENSES.md) for per-method/weight licenses.

## 🐍 Python and command line

Run any detector on an image or video and get the probability it is AI-generated:

```python
import synthscope

synthscope.list_models()                         # detectors + which weights are present
det = synthscope.load("fat_former")              # builds lazily; downloads backbones on first use
det.predict("photo.png")
# -> {'model': 'fat_former', 'fake_probability': 0.98, 'verdict': 'fake', 'confidence': 0.98, ...}

det.predict("clip.mp4")                    # image detectors sample frames; video detectors score the clip
synthscope.load("d3").predict("clip.mp4")        # D3 is training-free — no checkpoint needed
```

From the shell:

```bash
synthscope list                                  # list detectors and weight availability
synthscope detect photo.png --model fat_former   # human-readable verdict
synthscope detect clip.mp4  --model d3 --json    # machine-readable
```

Weights are read from `$SYNTHSCOPE_CKPT_DIR/<key>.pth` (default `~/.cache/synthscope/checkpoints`); pass
`synthscope.load(..., checkpoint="/path/to.pth")` to use your own weights. Training-free detectors
(D3, SPLIT, STALL) need none.

### 🤗 Model zoo (Hugging Face Hub)

`synthscope.load(...)` can fetch missing weights from a Hugging Face model-zoo repo (`SYNTHSCOPE_HUB_REPO`, or
`synthscope.load(..., repo="user/synthscope-checkpoints")`). **The public SynthScope zoo is not published yet**, so for now put the
weights in `SYNTHSCOPE_CKPT_DIR` yourself (each model's README links the official download), or host your own zoo:

```bash
synthscope pull --model clip                                 # fetch one checkpoint
synthscope push --repo user/synthscope-checkpoints --public        # publish SynthScope-trained checkpoints (license-safe)
```

`push` uploads only SynthScope-trained checkpoints by default; weights derived from authors' official
releases are held back unless you opt in and confirm the upstream license permits redistribution.

---

## 🔍 Detectors

Select a detector with `model@ModelConfig=image/<name>` (image) or `model@ModelConfig=video/<name>`. Most
methods freeze a large pretrained backbone and train a lightweight head/adapter; see each model's
`README.md` under [models/](models/) for details.

### 🖼️ Image detectors

| `model_type` | Method | Idea |
| --- | --- | --- |
| `clip` | **UnivFD / CLIP** (Ojha, CVPR'23) | Linear probe on frozen CLIP ViT-L/14 features. |
| `cnn` | **CNNDetection** (Wang, CVPR'20) | ImageNet ResNet-50 fine-tuned as real/fake. |
| `npr` | **NPR** (Tan, CVPR'24) | Small ResNet on neighboring-pixel residuals (up-sampling artifacts). |
| `fat_former` | **FatFormer** (Liu, CVPR'24) | Frozen CLIP + forgery-aware adapters + learnable text prompts. |
| `aide` | **AIDE** (Yan, ICLR'25) | ConvNeXt semantic features fused with low-level DCT/SRM cues (native-res 5-view). |
| `safe` | **SAFE** (Li, KDD'25) | Lightweight DWT high-frequency artifact detector + targeted augmentation. |
| `co_spy` | **Co-Spy** (Cheng, CVPR'25) | Adaptive fusion of a SigLIP semantic stream and an SD-VAE artifact stream. |
| `spai` | **SPAI** (Karageorgiou, CVPR'25) | Spectral reconstruction-similarity + context attention, any-resolution. |
| `vib_net` | **VIB-Net** (Zhang, CVPR'25) | Variational information bottleneck on frozen CLIP ViT-L/14 features; trained in SynthScope with a recipe reconstructed from the paper, which it reproduces. |
| `pgc` | **PGC** (Zhou, 2026) | LoRA-tuned DINOv2 + YCbCr-residual CNN, peak-guided calibration. |
| `cure` | **CuRe** (manic-cui, 2026) | Frozen Perception-Encoder Core L/14 + Q/V LoRA + source-response subspace, trained by regressing real↔generated mixing ratios on SD‑v1.4 only (official adapter). |
| `omniaid` | **OmniAID** (Guo, 2025) | Hybrid mixture of experts on CLIP ViT-L/14@336: a router picks semantic experts (human, animal, object, scene) and an always-on artifact expert sees every image. Official weights; `omniaid_genimage` is the GenImage-SD v1.4 release used for the paper's academic tables. |
| `d3qe` | **D3QE** (Zhang, ICCV'25) | Quantization error of a frozen LlamaGen VQ tokenizer, read by a transformer (its codebook-frequency bias is zero in the released weights) and fused with frozen CLIP ViT-L/14 features; built for autoregressive generators (official weights). |
| `dda` | **DDA** (Chen, NeurIPS'25 Spotlight) | DINOv2 ViT-L/14 + LoRA, trained only on MSCOCO with VAE-reconstructed fakes aligned to their reals in pixel and frequency space (official weights). |
| `bfree` | **B-Free** (Guillaro, CVPR'25) | DINOv2 ViT-B/14 with registers, trained end to end on bias-free data: inpainted fakes that share content and format with their real images; five 504 crops at native resolution (official weights, nonprofit license). |
| `moejepa` | **MoE-JEPA** (Teglia, ECCV'26 W) | Frozen V-JEPA 2 ViT-L (the image as a static clip) with a residual mixture of experts in its last blocks, gated-attention MIL pooling and a BayarConv noise branch; real / fully synthetic / tampered (official weights, SID-Set; also trained in SynthScope with the official recipe, which reproduces the paper). |
| `effort` | **Effort** (Yan, ICML'25) | CLIP ViT-L/14 fine-tuned only along the minor SVD direction of each attention projection (orthogonal subspace decomposition), keeping the pretrained principal subspace (official weights, GenImage SD v1.4; also `effort_chameleon`). |
| `ltf` | **LTF** (Chen, 2026) | Learning to Falsify: keeps the image at native resolution as a bag of 224 tiles plus a global view, reads each with frozen CLIP ViT-L/14, and pools them with hierarchical multiple instance learning (patch tokens inside a tile, then views) and a gated fusion head (official GenImage weights; evaluation only, training is not ported). |
| `mirror` | **MIRROR** (Liu, NeurIPS'26) | Frozen DINOv3 ViT-H+/16 + LoRA; a memory bank (real-image prototypes in the paper; the code's seeded default initialization in the released checkpoint) rebuilds an "ideal reference" of the input's features by sparse attention, and the gap to it (plus the retrieval uncertainty and the CLS token) gives the score (official weights; licence unclear, so not redistributed). |
| `vina` | **VINA** (Li, 2026) | One DINOv3 ViT-L/16 fine-tuned end to end with a linear head on images and video frames together: video acts as a natural augmentation (compression, motion blur, varied content), so the same model detects AI-generated images (`vina`) and videos (`vina_video`, see below). Official `140k+DDA` weights; licence unclear, so not redistributed. |
| `remot` | **ReMoT** (Guo, 2026) | A frozen DINOv3 ViT-L/16 reads two aligned views of the image, its RGB pixels and their one-level wavelet (DWT) subbands, in one staged joint attention; fusion queries read both streams and a linear head gives the verdict, so only 3,074 parameters are trained (on GenImage SD v1.4). Official weights (they hold DINOv3, under the DINOv3 License); not on the Space. |
| `probe` / `probe_resnet` | **PROBE** (Cao, ICML'26) | A training recipe that uses the detector as a critic: an image generator is steered by small edits of its internal representations towards realistic images the detector gets wrong, and the detector is refined on them. The released detectors are plain single-logit classifiers, a fine-tuned DINOv2 ViT-L/14 with registers (`probe`) and a ResNet-50 trained on GenImage SD v1.4 (`probe_resnet`); an image is scored as the mean logit of its non-overlapping 336 (DINOv2) / 224 (ResNet) patches at native resolution (official weights; no training code is released; licence unclear, so not redistributed). |
| `ns_net` | **NS-Net** (Yan, IEEE TMM'26) | CLIP ViT-L/14 + LoRA reads a 224 image of the 24 lowest- and 25 highest-entropy 32×32 patches of the input; a BLIP caption of the image is encoded by CLIP's text tower, and the image features are projected onto the null space of the batch's caption embeddings (semantics removed) before a linear head (official weights; licence unclear, so not redistributed; the null space is built per batch, so a score depends on the batch it is scored in; results: see the [model README](models/image/ns_net/README.md)). |
| `veritaspp` | **Veritas++** (Tan, 2026) | A multimodal-LLM detector: Qwen3-VL-8B fine-tuned to look at an image, write a human-like rationale with self-checks (about 500 tokens) and end with `<answer> real </answer>` or `<answer> fake </answer>`. The first member of the VLM kind (`models/vlm/`, a family adapter other VLMs plug into). Official weights, inference only, still images only, one image at a time (about 17 s on an RTX A5000, 19-23 GB); P(fake) is the fake-minus-real logit at the answer token, so it is near 0 or 1. Apache-2.0 code, weights and base model, but a 17.5 GB multi-file folder: not in the model zoo and not on the Space (download it with the `hf download` command in its README). |
| `adb_vlm` | **Align, Don't Blend** (Chen, ACM MM'26), VLM branch | The paper ORs a vision-language model that judges semantic plausibility with a pixel-artifact expert (DDA); this key is the VLM branch alone: Qwen2.5-VL-7B-Instruct with the authors' LoRA (unmerged), which writes a short rationale and answers "This is an authentic / AI-generated image.". Official adapter, inference only, still images one at a time (about 5 s on an RTX A5000, 17.3 GB); P(fake) is the AI-minus-authentic logit at the verdict word the official parser reads (the answer tag, or a tag-less final line). The full method is `adb_full`. Apache-2.0 code and adapter; not on the Space (a 7B VLM needs a GPU) and not mirrored to the model zoo. |
| `adb_full` | **Align, Don't Blend** (Chen, ACM MM'26), full method | The paper's detector: the VLM branch (`adb_vlm`) OR the pixel-artifact expert, which is the released DDA checkpoint (`dda`; confirmed by the authors). The official rule of `predict.py`: fake if the VLM answers "AI-generated" or DDA's P(fake) >= 0.5. P(fake) is the larger of the two, with the VLM's clamped to its verdict's side of 0.5, so it is >= 0.5 exactly when the official decision is fake. Identical decisions to the official `predict.py` @ cf168db (24 / 24 images); full WildRF 93.01 and full AIGI-Bench 89.22 vs the paper's 92.9 and 88.8. No weights of its own; still images one at a time; Apache-2.0; not on the Space (a 7B VLM needs a GPU). |
| `fakevlm` | **FakeVLM** (Wen, NeurIPS'25) | A multimodal-LLM detector that explains its verdict: LLaVA-1.5-7B fine-tuned on FakeClue (over 100,000 real and synthetic images with artifact explanations) answers "This is a real / fake image." and then describes the artifacts. Official weights, inference only, still images one at a time, the official greedy decoding (256 tokens; about 0.6 s for a bare verdict, up to 8.3 s with a full explanation on an RTX A5000, 15.1 GB); the image is seen as a 336x336 centre crop. P(fake) is the fake-minus-real logit at the first verdict word it writes. GenImage is in its training data. No licence on the code or the weights (Llama 2-licensed base): not in the model zoo and not on the Space. |
| `dinov2` / `dinov3` / `adapted_dino` | DINO probes | DINOv2/v3 backbone + linear head (or per-block adapters). |

### 🎬 Video detectors

| `model_type` | Method | Idea |
| --- | --- | --- |
| `d3` | **D3** (Zheng, ICCV'25) | Training-free: second-order dynamics of frozen X-CLIP frame features (disentangled detail dynamics). |
| `split` | **SPLIT** (Hyun, ECCV'26) | Training-free: two-step temporal roughness times spatial motion incoherence of frozen X-CLIP patch tokens. |
| `restrav` | **ReStraV** (Internò, 2025) | Geometry of the frame-embedding trajectory in a frozen DINOv2 space, scored by a small MLP. |
| `stall` | **STALL** (Ben Hayun, CVPR'26) | Training-free: spatio-temporal whitened log-likelihoods under real-video statistics (DINOv3). |
| `nsg_vd` / `nsg_vd_pika` / `nsg_vd_unbalance` | **NSG-VD** (Zhang, NeurIPS'25) | Physics-driven and training-light: a pre-trained 256x256 diffusion model gives the spatial score of 8 frames, which is divided by their temporal change (the normalized spatiotemporal gradient); a deep-kernel MMD against the features of 100 real MSR-VTT reference videos is thresholded at 1. The three keys are the released MMD-MP checkpoints (trained on SEINE, Pika, and 1,000 SEINE fakes; `nsg_vd` is the default). Needs ffmpeg 4.2 (the build changes the frames), a 2.2 GB diffusion model and a 482 MB reference file; Apache-2.0 code and weights, but the reference file is MSR-VTT-derived (research use), so it is not redistributed and not on the Space. |
| `wevis` | **WeVisForensics** (Du, 2026) | An agentic detector that investigates the video: a Qwen3.5-4B investigator (LoRA) looks at a 1 fps overview, calls up to four inspectors (the same base with their own LoRAs: visual appearance, physical consistency and common sense on a time window, OCR on a frame) and answers real or fake. The official code and weights run unmodified with greedy decoding, in a separate process under their own pinned transformers 5.23 / PaddleOCR runtime; the audio tools are off. P(fake) is the fake-minus-real logit at the final verdict token, read during generation, so it is near 0 or 1. About 41 s and 5 model calls per video, about 22 GB of GPU memory (a 48 GB GPU for long HD clips). Apache-2.0, but several folders and a GPU: not in the model zoo and not on the Space. |
| `vina_video` | **VINA** (video) | The same model as `vina`, run with the paper's video protocol: ffmpeg writes the clip as JPEG frames at 2 fps and the central frame is scored like an image (sigmoid of the mean frame logit). Needs an ffmpeg binary. |
| `waverep` / `waverep_g4` | **WaveRep** (Corvi, NeurIPS'25) | A DINOv2 ViT-B/14 with registers fine-tuned end to end on single video frames; the contribution is the training data and a wavelet-band augmentation that pushes the detector towards the diagonal mid-high frequencies generators leave behind. A clip is scored as the mean logit of its first 64 frames (OpenCV, 504 centre crop), `waverep` = "a single generator" per the official demo README (we infer Pyramid Flow, the paper's detector), `waverep_g4` = "four generators" (official weights; GRIP non-profit licence; served on the free, non-commercial Space under that licence, with credit). |

Image detectors can also score a video: they run frame by frame and average the result.

---

## 📊 Benchmarks

> **Setting up the benchmarks?** The [benchmark guide](docs/BENCHMARKS.md) explains the three kinds of benchmark below, where to
> get each dataset (with a download helper), the exact commands, run times, and how results show up in the web page.

| Benchmark | Question it answers | Run | Shown in |
| --- | --- | --- | --- |
| **Paper reproduction** | Does our port match the published numbers? | `benchmark/bench_eval.py` | Leaderboard tab |
| **Generator benchmark** | How do detectors do against a given image generator (FLUX, Qwen, ...)? | `benchmark/generator_bench.py` | Generator benchmarks tab |
| **Standardized submissions** | A versioned, comparable table anyone can submit to | `benchmark/evaluate.py` | [LEADERBOARD.md](LEADERBOARD.md) |

### 📥 Datasets download and organize themselves

You don't hunt for benchmark data or rearrange folders. Every supported dataset has a config that records its official source,
and its built-in loader **downloads it, unpacks it safely and restructures it into one common layout**
(`<generator>/{0_real,1_fake}/…`) that every tool in SynthScope reads: the evaluators, the training loop and the web page's
*Browse datasets* tab.

```bash
python benchmark/download_dataset.py --list                                          # all supported datasets and where they come from
python benchmark/bench_eval.py --model npr --dataset commgen15 --root /data/CommGen15   # download if missing, then evaluate
python benchmark/download_dataset.py commgen15 --root /data/CommGen15                  # or only download + lay out
```

`bench_eval.py --dataset` does it all in one step: it downloads the dataset if it isn't on disk, finds the folder to evaluate and
the right grouping profile on its own, and prints per-generator results. Run it again and it reuses what is already there.

Training does the same on its own: a dataset config with `prefetch: true` fetches its data the first time you use it
(`DatasetConfig.root_dir=...` chooses where). Some sets are large (for example AIGIBench is about 220 GB), so check your disk
first. Full details: [benchmark guide](docs/BENCHMARKS.md#2-datasets-for-the-paper-benchmarks).

**Supported benchmark datasets** — 20 image and 10 video. *Auto* means the loader downloads and arranges it.

| Dataset (`config name`) | What it is | Source | Download |
| --- | --- | --- | --- |
| `cnndetection` | ForenSynths: ProGAN training set, GAN test sets | Google Drive | Auto |
| `universialfakedetection` | UnivFD test sets (LDM, Glide, DALL·E, guided) | Google Drive | Auto |
| `genimage`, `genimage_full` | GenImage: SD-v1.4 training set, 8 generators | Hugging Face | Auto |
| `aigibench` | AIGIBench | Hugging Face | Auto |
| `aigcdetect` | AIGCDetectBenchmark, 17 generators | ModelScope | Auto |
| `cospy` | Co-Spy-Bench | Hugging Face | Auto |
| `synthbuster` | Synthbuster | Zenodo | Auto |
| `ditfake`, `commgen15` | DiTFake, CommGen15 (commercial generators) | Hugging Face | Auto |
| `realchain` | RealChain: 7 recent generators (FLUX.1, SD 3.5, Qwen-Image, NanoBanana, ...), JPEG-degraded; non-commercial license | Hugging Face | Auto |
| `evalgen` | EvalGEN: 5 diffusion + autoregressive generators, paired with MSCOCO val2017 reals | Hugging Face + cocodataset.org | Auto |
| `synthwildx` | SynthWildX: DALL·E 3, Firefly, Midjourney images posted on X (posts deleted since release are skipped) | X, via the official URL list | Auto |
| `wildrf` | WildRF: real and fake images from Facebook, Reddit and Twitter | Google Drive | Auto |
| `bfree_online` | BFree-Online: viral real and fake images, several web copies each (dead links are skipped); nonprofit use only | the web, via the official URL list | Auto |
| `sidset` | SID-Set (SIDA): social-media images, real vs fully synthetic and vs tampered (60k test images) | Google Drive | Auto |
| `rrdataset` | RRDataset: real vs AI images as created, after sharing online, and after re-digitization (51k images) | Zenodo | Auto |
| `diffusionforensics`, `diffusion1kstep` | DiffusionForensics, Diffusion-1kStep | Google Drive | Auto |
| `freqnetdetection` | FreqNet GAN set | Google Drive | Auto |
| `evalcrafter`, `genvidbench`, `videofeedback`, `comgenvid` | video benchmarks | Hugging Face | Auto |
| `genvideo` | GenVideo-Val: 10 video generators vs 10,000 MSR-VTT reals (D3, STALL) | ModelScope | Auto |
| `videophy` | VideoPhy: 10 text-to-video generators (dead links skipped), paired with MSR-VTT reals | the web, via the official URL list | Auto |
| `vidprom` | VidProM: ModelScope, Pika, Text2Video-Zero, VideoCrafter2 (first 1,000 clips each; the full set is terabytes); non-commercial license | Hugging Face | Auto |
| `genbuster`, `genbuster_pp` | GenBuster-Bench (1,000 real vs 2,150 generated clips: in-domain, OOD and in-the-wild generators) and GenBuster-Bench++ (video track, 1,000 vs 1,000), the BusterX benchmarks WeVisForensics reports; MIT | Hugging Face | Auto |
| `physics_iq` | Physics-IQ | official site | Place by hand in the same layout |

The **Leaderboard** tab covers 30+ benchmark groups across these datasets. 🌍 **How do the detectors hold up on recent
and in-the-wild images?** [docs/WILD_BENCHMARKS.md](docs/WILD_BENCHMARKS.md) scores all 20 image detectors on RealChain,
EvalGEN, SynthWildX, WildRF, BFree-Online and RRDataset.

### 🏁 Standardized leaderboard

[LEADERBOARD.md](LEADERBOARD.md) is a smaller, **versioned** table with a fixed protocol per track (fixed test set, per-generator
metrics, one evaluation pipeline), so anyone can submit a comparable number. It currently has 3 tracks (ForenSynths, GenImage
SD-v1.4, GenVideo-Val) and grows as protocols are fixed; the protocol is in [benchmark/](benchmark/).

```bash
python benchmark/evaluate.py --model fat_former --track forensynths --data <root> \
    --out benchmark/submissions/fat_former.json
python benchmark/leaderboard.py        # refresh the table
```

Submit your own result via PR — one JSON under [benchmark/submissions/](benchmark/submissions/); CI
validates it against the [schema](benchmark/schema.json).

### ✅ Does each detector match its paper?

Each published detector is checked against its own paper, through the same SynthScope pipeline. One headline benchmark per
detector is below; the Leaderboard tab and each model's `README.md` list every benchmark, and
[`repro/AGGREGATED_BENCHMARK.md`](repro/AGGREGATED_BENCHMARK.md) has the per-generator tables. *Official* means the authors'
released weights run through SynthScope; otherwise the number is from our own retrained checkpoint. Numbers are mAP unless noted.

| Detector | Headline benchmark | Paper | SynthScope | Status |
| --- | --- | ---: | ---: | --- |
| CLIP / UnivFD | UniversalFakeDetect | 95.0 | 96.44 | ✅ reproduced |
| CNNDetection | ForenSynths (the paper's 11 generators) | 90.8 | 90.44 | ✅ reproduced |
| FatFormer | ForenSynths-8 | 99.7 | 99.70 (official); 99.56 (trained in SynthScope, 97.29 acc vs 98.4) | ✅ official weights match; our training reproduces the paper within the 2-pt tolerance (mAP -0.14, acc -1.1) |
| NPR | GANGen-Detection | 96.6 | 96.49 (official) | ✅ official weights match |
| AIDE | GenImage | 86.9 acc | 85.9 acc (official); 80.7 acc / 93.9 mAP (trained in SynthScope with the official recipe) | ✅ official weights match; ⚠️ our training stays 6.2 pt below the paper on acc (outside the 2-pt tolerance): in-domain SD-v1.4 matches, transfer to ADM / Midjourney / VQDM is weaker |
| SAFE | GenImage-8 | 99.3 | 99.51 | ✅ reproduced |
| Co-Spy | Co-Spy-Bench | 96.0 | 96.70 | ✅ reproduced |
| PGC | GenImage | 100 | 100 (official) | ✅ official weights match |
| CuRe | 7 of its paper's benchmarks (AIGIBench, AIGCDetect, RealChain, EvalGEN, SynthWildX, WildRF, RRDataset) | 92.8 · 89.3 · 79.7 · 98.1 · 92.7 · 95.8 · 81.5 acc | 92.85 · 89.30 · 79.69 · 98.14 · 92.69 · 95.89 · 82.04 acc (official); 91.12 · 92.01 · 72.75 · 93.32 · 91.76 · 95.58 · 73.46 acc (trained in SynthScope, the paper's recipe with early stopping by a pre-registered non-benchmark rule + DDA-style augmentation) | ✅ official weights match; ⚠️ our training partially reproduces the paper (4 of 8 comparable benchmarks: the 7 listed + BFree-Online; mean 85.2 vs 90.1; BFree-Online, RRDataset, RealChain, EvalGEN below), details in `models/image/cure/README.md` |
| DDA | 6 of its paper's benchmarks (AIGCDetect, ForenSynths, EvalGEN, SynthWildX, WildRF, GenImage) | 87.8 · 81.4 · 97.2 · 90.9 · 90.3 · 91.7 acc | 87.84 · 81.43 · 96.86 · 90.80 · 90.20 · 89.37 acc (official); 89.58 · 80.79 · 96.79 · 88.00 · 90.56 · 91.35 acc (trained in SynthScope) | ✅ official weights match 5; our training reproduces 6 of 7 incl. GenImage |
| MIRROR | 10 of its README's benchmarks (AIGCDetect, GenImage, UnivFakeDetect, Synthbuster, EvalGEN, SynthWildX, WildRF, AIGIBench, BFree-Online, RRDataset) | 97.3 · 99.8 · 92.4 · 99.2 · 99.8 · 95.1 · 97.8 · 94.9 · 97.6 · 88.3 bAcc (DINOv3-H+) | 97.39 · 99.78 · 92.44 · 99.28 · 99.85 · 95.08 · 97.88 · 94.98 · 97.40 · 86.91 bAcc (official) | ✅ official weights match 9 of 10 (RRDataset 1.4 short); DRCT-2M, Chameleon, CO-SPY in-the-wild not run |
| OmniAID | GenImage · AIGCDetect · Mirage-Test (GenImage-SD1.4 release) | 95.94 · 88.87 · 51.10 acc | 95.82 · 88.87 · 51.10 acc (official) | ✅ official weights match |
| D3QE | ARForensics · ForenSynths-7 · GenImage-6 | 82.11 · 83.73 · 78.61 acc | 81.74 · 83.45 · 79.44 acc (official) | ✅ official weights match |
| LTF | GenImage (8 subsets, full official val, 100,000 images) | 98.4 acc | 98.36 acc (official weights, full 100k val); on a 33k subset the official code and SynthScope both give 98.38 | ✅ official weights match |
| VINA | ForenSynths · UniversalFakeDetect · DiTFake · ARForensics (6 shared subsets) · GenImage (full val) · GenVideo-Val | 86.99 · 94.84 · 97.98 · 96.36 · 94.74 · 96.9 acc (ARForensics: mean of the paper's six per-subset values) | 86.93 · 94.84 · 97.98 · 96.36 · 94.74 · 96.86 acc (official weights; pooled accuracy per subset, the paper's metric) | ✅ official weights match on these 6; SynthWildX and WildRF are below the paper (mean 91.82 vs 92.8 and 96.12 vs 97.13, from the paper's per-subset values) and AIGIBench differs (-1.2 / +1.8), but the official code gives the same scores on our files, so the gap is data, not code |
| PROBE | GenImage (val100k, fakes JPEG q96) · SynthWildX · WildRF · AIGI-Bench (CommunityAI + SocialRF) | DINOv2: 96.8 · 96.4 · 96.9 · 89.9 bAcc; ResNet-50: 78.4 · 75.6 · 81.3 · 70.4 bAcc | DINOv2: 97.47 · 97.30 · 96.92 · 89.88 bAcc; ResNet-50: 78.38 · 75.20 · 81.63 · 70.44 bAcc (official weights) | ✅ official weights match these 4 (DINOv2 within 0.9 per benchmark; DINOv2's ADM, GLIDE and BigGAN are about 2 points above the paper while SynthScope equals the official code on every file compared; GenImage fakes are JPEG q96 and sdv1.5 has 8000 images per class here vs 6000 in the paper). Synthbuster uses 5000 MSCOCO reals instead of the paper's RAISE-1k (98.20 / 83.75 vs 97.5 / 79.1, not like-for-like); Chameleon and AIGI-Quality-Paradox not run, so the paper's 7-benchmark averages are not comparable |
| Veritas++ | WildRF (full data, 2,503 images) · RealChain (1,008-image subset) · EvalGEN (500-fake subset) | 96.4 · 82.3 · 99.5 acc | 95.65 · 82.74 · 98.20 acc (official weights, greedy decoding; EvalGEN balanced 99.10) | ⚠️ partial: WildRF is within 1 point on the full test set (-0.75); with the authors' sampled setting it is 96.46 on a 988-image subset (greedy on the same subset: 95.65); RealChain is +0.44 but on a 7% subset; EvalGEN is **not reproduced** on full data (a 500-fake subset of 55,298: -1.30 on fakes only, which is our inference of the paper's metric, -0.40 balanced). On 15 benchmarks subsampled to identical images it is 1st of 28 on RRDataset and RealChain, 25th on ForenSynths; JPEG95 costs it 5.26 points on UFD-8 (median detector 2.08). Details in `models/image/veritaspp/README.md` |
| Align, Don't Blend (full method, `adb_full` = VLM OR DDA) | WildRF (full data, 2,503) · AIGI-Bench CommunityAI + SocialRF (full data, 18,000) · BFree-Online (807 of 1,111 held) · GenImage (10,000: 625 + 625 per generator) and AIGCDetect (3,400: 100 + 100 per generator), fakes JPEG q96 | 92.9 · 88.8 · 97.5 · 91.7 · 87.7 bAcc | 93.01 · 89.22 · 96.84 · 88.86 · 84.76 bAcc (official weights, the request of `predict.py` @ cf168db, VLM bf16 greedy on RTX A5000) | ✅ official on full WildRF (+0.11; Twitter -2.10) and full AIGI-Bench (+0.42); BFree-Online (-0.66) close on partial data; GenImage / AIGCDetect samples below (-2.84 / -2.94; reference). Synced to upstream cf168db, paired change on the same images: WildRF +1.79 (2,503), AIGI-Bench +1.97 (the earlier 9,000), BFree-Online -0.09 (807), GenImage +2.16 (10,000), AIGCDetect +0.88 (the earlier 1,020). Fidelity vs the unmodified official `predict.py` @ cf168db: identical final, DDA and VLM decisions and VLM text 24 / 24 (bf16 and float32). CO-SPY in-the-wild not held. Details in `models/image/adb_full/README.md` |
| Align, Don't Blend (VLM branch, `adb_vlm`) | WildRF (full data, 2,503 images) · BFree-Online (269 real + 500 fake subset) · AIGI-Bench CommunityAI + SocialRF (40-image slices) · GenImage and AIGCDetect (subsets, fakes JPEG q96) | no VLM-only number in the paper; its numbers are the full method (row above) | 93.98 · 87.96 · 82.50 · 65.97 · 63.92 bAcc (official adapter, VLM branch alone, greedy) | reference (no paper number for the branch; measured with the upstream f4b4794 request, the cf168db numbers are in its README). Fidelity vs the official ms-swift (pt backend): 16 / 16 identical text, tokens and verdicts. On 15 benchmarks subsampled to identical images it ranks 5th-8th of 28 in the wild (WildRF, EvalGEN, BFree-Online, SynthWildX, RRDataset, RealChain) and last on UFD-8 (52.88). The AIGCDetect fake-JPEG protocol is our inference. Details in `models/image/adb_vlm/README.md` |
| FakeVLM | none of the paper's benchmarks is held (FakeClue, LOKI, DMimage, DD-VQA, FF++); 15 benchmarks subsampled to identical images instead | — | held-out mean (14 benchmarks, without the in-distribution GenImage) 84.15 acc / 91.16 AUROC; with GenImage 85.19 / 91.74 (official weights, greedy) | ⚠️ not compared: no paper benchmark is held, so there is no reproduction claim. Fidelity: first sentence and parsed verdict equal all five official `eval.py` runs on 16 / 16 images; text equal to the official code run one image at a time under transformers 4.45.2 on 16 / 16. GenImage is in its training data (99.70, 1st of 28). 2nd of 28 on UFD-8, DiTFake and ARForensics; weak in the wild, where it calls real photos fake (SynthWildX 65.46, WildRF 64.11). JPEG95 drops UFD-8 from 97.02 to 65.67 (reals 98.61 unchanged, fakes 95.44 -> 32.74). Details in `models/image/fakevlm/README.md` |
| NS-Net | UniversalFakeDetect · AIGCDetectBenchmark · AIGIBench · ARForensics (the paper's Tables III · I/II · IV · V) | 98.5 acc / 99.9 AP · 93.2 mAcc / 99.2 mAP · 87.0 average acc · 98.3 acc / 99.7 AP | 98.46 / 99.86 · 93.17 / 99.19 · 87.03 · 98.33 / 99.68 (official weights, batch 32, threshold 0.5) | ✅ official weights match on all four (every subset within 1 point of the paper, except ADM AP 98.04 vs 100.0 where the authors' own log says 97.9) |
| ReMoT | GI-QF96 (GenImage full val, fakes JPEG q96) · AIGCB-QF96 (AIGCDetect, fakes JPEG q96) · EvalGEN · Mirage-Test · SynthWildX · WildRF | 92.3 · 89.1 · 96.3 · 84.1 · 90.0 · 94.2 bAcc (EvalGEN: fake accuracy; Mirage-Test: Anime by fake accuracy) | 92.31 · 89.05 · 95.90 · 84.11 · 90.00 · 94.17 bAcc (official weights) | ✅ official weights match 5 of 6 (GI-QF96, AIGCB-QF96, WildRF, SynthWildX and Mirage-Test within 0.1 per subset; EvalGEN 0.4 below, Flux 2.6 below). Synthbuster is not comparable (our 5,000 MSCOCO reals instead of RAISE-1k: 97.39 vs 93.5) and Chameleon is not held, so the paper's eight-group average is not formed. Details in `models/image/remot/README.md` |
| B-Free | SynthWildX · WildRF (Facebook / Reddit / Twitter) | 95.6 · 95.6 / 86.2 / 97.3 bAcc | 95.64 · 95.31 / 86.47 / 97.66 bAcc (official) | ✅ official weights match |
| Effort | GenImage (8 subsets) · UniversalFakeDetect (19 subsets, ProGAN-trained) | 91.1 acc · 99.41 mAP / 95.19 acc | 89.83 acc (official) · 99.20 mAP / 94.81 acc (trained in SynthScope) | ✅ official weights match; our training reproduces the UFD table (the authors released no ProGAN checkpoint) |
| MoE-JEPA | SID-Set (3-way: real / fully synthetic / tampered) | 95.54 acc | 96.37 acc (official) | ✅ official weights match |
| STALL (video) | GenVideo-Val | 80 AUROC | 83.5 AUROC | ✅ reproduced |
| WaveRep (video) | The 8 GenVideo generators of the paper's Tables 1 and 7 (GenVideo-Val, full data); the paper's own 7-generator test set is not held (YouTube reals) | 94.83 bAcc · 98.03 AUC (mean of the paper's printed per-generator values; `waverep` = the paper's single-generator model) | 90.30 bAcc · 95.73 AUC (official weights; `waverep_g4`, trained on four generators: 96.30 · 99.05) | ⚠️ partial: 5 of the 8 generators within about 2 points; HotShot (60.1 vs 81.4 bAcc), Show-1 (79.7 vs 92.1) and LaVie (92.1 vs 95.5) are **not reproduced** (HotShot: fake recall 21%, AUC 75.6 vs 91.0; cause untested, the paper does not say which reals it paired). The official demo and SynthScope agree on 180 of 180 files (max logit diff 1e-5). Zero-shot rows (VideoPhy, VidProM, EvalCrafter) are in the model README, not paper reproductions |
| NSG-VD (video) | GenVideo-Val, the authors' released-CSV protocol (500 per generator; Sora 51 + 56); the paper's own protocol (120 + 120 per generator, confirmed by the authors 2026-11-13) is run as L120: the default checkpoint matches paper Table 2, the other two do not match Tables 1 and 3 | released results CSV (not the paper): 88.97 acc · 97.68 AUROC (`nsg_vd`; paper Table 2: 86.05 · 95.46) | 88.96 acc · 97.50 AUROC (SynthScope); 89.22 · 97.51 (official code on our data) | ⚠️ partial: the released-CSV protocol **reproduces** for all 3 keys (per-generator accuracy, recall, F1 and precision within 0.43 of the CSV, both paths); under the paper's own protocol (L120) the default checkpoint **reproduces paper Table 2** (all four metrics within 2 points; Sora 51 fakes here, 56 in the paper), while `nsg_vd_pika` and `nsg_vd_unbalance` do **not** reproduce Tables 1 and 3 (recall +8.65 and +5.45 above the paper; the released checkpoints are separate training runs, not those behind the tables, per the authors (2026-11-15); the released CSVs differ from the tables by up to 7.8); Sora AUROC is 0.3 to 0.9 below the CSV for every checkpoint (unexplained). Exact parity with the official code at its batching; the served path differs by up to 0.27 per video (28-33 of 9,107 verdicts). Accuracy is the official pooled accuracy. Zero-shot rows (VidProM, VideoPhy, EvalCrafter) are in the model README, not paper reproductions |
| WeVisForensics (video agent) | GenBuster-Bench · GenBuster-Bench++ (the paper's GB / GB++; a 40% subsample of every folder, 1,260 + 800 clips) | 97.7 · 97.5 acc | 97.30 [96.25, 98.06] · 97.88 [96.62, 98.67] acc (official weights, greedy, audio off; one row per clip, 95% Wilson interval) | ⚠️ partial: GenBuster-Bench / ++ **reproduce the paper on a 40% subsample** (both paper values inside our intervals), but they are **in-distribution** (GenBuster-200K is in its training data), so this is not a held-out result. Fidelity: identical traces, texts and verdicts to the official transformers backend on 17 / 17 clips (the authors' vLLM engine is not reproduced). **Held-out headline:** on 4 held subsets (GenVideo-Val, VideoPhy, VidProM, EvalCrafter) against 8 video detectors on identical files it ranks **7th of 9** (85.59 acc / 90.23 AUROC; SPLIT 99.41), because it calls about 1 in 4 of the low-resolution MSR-VTT reals fake (real accuracy 72-75, fake 97.7-98.4). Details in `models/video/wevis/README.md` |
| ReStraV (video) | GenVidBench | 93.0 avg. acc (4 Main-task generators) | 93.3 acc on those 4 generators; 92.7 mAP / 86.9 acc on all 8 | ✅ close on the paper's 4 generators (not the paper's train/test split); lower on all 8 (Text2Video-Zero 45.3) |
| D3 (video) | GenVideo-Val · EvalCrafter · VideoPhy | 98.5 · 98.9 · 99.2 AP | 99.0 · 99.3 · 99.5 AP | ✅ reproduced (official code on our data: 97.9 · 98.7 · 98.8) |
| SPLIT (video) | GenVideo-Val, MSR-VTT-calibrated (fake recall at FPR 0.1 / 1 / 5%) | 82.1 · 91.7 · 97.2 | 98.9 · 99.9 · 100.0 | ✅ reproduced (official code on our data: 82.2 · 90.2 · 96.9) |
| SPAI | GenImage | not reported | 94.22 (official) · 94.67 (trained in SynthScope) | ✅ our training reproduces the official weights (the paper's own test set is not in SynthScope yet) |
| VIB-Net | 15 generators (7 GenImage + 8 GANs), SD-v1.4-trained | 95.53 AP · 85.83 acc | 94.08 AP · 85.22 acc (trained in SynthScope) | ✅ reproduced by our training |

---

## 🏋️ Train your own

Compose three Hydra config groups and override any field with dot-paths:

```bash
accelerate launch --config_file accelerate_config.yaml --num_processes 2 main.py \
  trainer@TrainerConfig=image/aide model@ModelConfig=image/aide dataset@DatasetConfig=image/genimage \
  DatasetConfig.train_batch_size=16 logger.name=aide
```

Or use a method's ready-made recipe in [experiments/](experiments/) (e.g. `bash experiments/image/aide.sh`).
Datasets (`dataset@DatasetConfig=<name>`) auto-download to their `root_dir` and restructure into the
common `<generator>/{0_real,1_fake}` layout; each model config lists its preprocessing (`eval_transform_list`,
`train_transform_list`, ...) as named steps from [transformations.py](transformations.py).
Training interleaves validation/test each epoch and logs per-generator metrics to Weights & Biases.
See [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/ADD_DETECTOR.md](docs/ADD_DETECTOR.md) to add a detector.

---

## 📚 Awesome AI-Generated Image and Video Detection

[docs/CONFERENCE_PAPERS.md](docs/CONFERENCE_PAPERS.md) is a curated list of **264 peer-reviewed papers** on detecting AI-generated
images and videos (2020 onwards), grouped by venue and year, with first author, paper, arXiv and code links, and tags (`Image`,
`Video`, `Benchmark`, `Localization`, `MLLM`); ✅ marks the detectors you can run in SynthScope. Every entry links to its official
proceedings page or accepted OpenReview decision, [`tools/check_conference_list.py`](tools/check_conference_list.py) checks the
list, and it is updated monthly. The web demo's **Papers** tab shows the same list with filters.

**Per venue:** CVPR 56 · ICCV 14 · ECCV 17 · NeurIPS 46 · ICLR 16 · ICML 33 · AAAI 24 · IJCAI 7 · ACM MM 32 · KDD 2 · WACV 12 ·
TPAMI 3 · IJCV 2.

---

## 🤝 Contributing and license

Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/ADD_DETECTOR.md](docs/ADD_DETECTOR.md) for how to add a
detector, and submit benchmark results through a pull request. SynthScope is released under the [Apache 2.0 license](LICENSE);
the third-party detectors, weights and datasets it loads keep their own licenses ([LICENSES.md](LICENSES.md)). To cite it, use
[CITATION.cff](CITATION.cff).

⭐ **If SynthScope is useful for your research, please star the repository and cite it** — GitHub's "Cite this repository"
button (from [CITATION.cff](CITATION.cff)) gives the BibTeX. Please also cite the papers of the detectors you use; each
model's README links them. Coding agents: see [AGENTS.md](AGENTS.md) for how to use and extend the toolkit.
