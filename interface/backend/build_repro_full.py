"""Build interface/backend/repro_full.json: per-method list of ALL reported benchmarks with
SEPARATE columns for the SynthScope-trained checkpoint and the official-weights-in-SynthScope-class number.

Source of truth = the verified specs in repro/benchmark_specs/*.json. Numbers that the specs only
record in prose notes (the AGID/official split is structured inconsistently across methods) are
pulled into an explicit, auditable VAL table below — every value here traces to a file under
repro/bench_results/ (see the per-row tags in the spec notes). Run with --audit to print the table.
"""
import json, glob, os, sys
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[2])   # the repository root, wherever it is checked out

# (model, benchmark-name-substring) -> verified {synthscope:{...}, official:{...}} numbers.
# These resolve the SynthScope-vs-official ambiguity in the spec our_number dicts and surface the number
# that the spec only kept in prose. Each traces to a repro/bench_results/*.json (tag in spec note).
VAL = {
    # AIGCDetect is the ProGAN-trained setting (B1); we only retrained the SDv1.4 setting, so no SynthScope_train here.
    ("aide", "AIGCDetect"):              {"official": {"map": 97.94, "acc": 91.89}},
    # SynthScope_train = the official AIDE recipe in SynthScope (experiments/image/aide.sh; train job 281041, model_best = epoch 4,
    # eval DAS6 job 66956, tag aide_trained_genimage8: the full GenImage_full/test, the same data as the official row). Below the
    # paper (acc -6.15) and the official weights (mAP -3.22); the previous native-res retrain (aide_native_v2/model_2, 96.42 / 77.87 on
    # 300 images per class) had the higher mAP and the lower accuracy.
    ("aide", "GenImage"):                {"official": {"map": 97.12, "acc": 85.91}, "synthscope": {"map": 93.9, "acc": 80.73, "auroc": 91.66}},
    # ForenSynths = the paper's 11 generators (no StyleGAN2 / WhichFaceIsReal), recomputed from the per-generator entries
    # of {clip,cnn}_{synthscope,official}_forensynths.json; the 8-GAN subset gives clip 97.22 / 96.96, cnn 94.42 / 92.67.
    ("clip", "ForenSynths"):             {"synthscope": {"map": 92.83, "acc": 85.39}, "official": {"map": 92.33, "acc": 80.58}},
    ("clip", "UniversalFakeDetect"):     {"synthscope": {"map": 96.44, "acc": 87.23}, "official": {"map": 95.66}},
    ("cnn", "ForenSynths"):              {"synthscope": {"map": 90.44, "acc": 74.57}, "official": {"map": 90.77, "acc": 75.82}},
    # synthscope Co-Spy-Bench / GenImage = cospy_full/model_1.pth, the checkpoint promoted to co_spy.pth (2026-06-08).
    ("co_spy", "Co-Spy-Bench"):          {"synthscope": {"map": 96.7, "acc": 90.28}, "official": {"map": 86.65, "acc": 83.88}},
    ("co_spy", "AIGCDetect"):            {"official": {"map": 94.59, "acc": 89.25}, "synthscope": {"map": 84.91}},
    ("co_spy", "GenImage"):              {"official": {"map": 92.41}, "synthscope": {"map": 90.59, "acc": 76.23}},
    ("co_spy", "ForenSynths"):           {"official": {"map": 87.97}, "synthscope": {"map": 96.17}},
    # CuRe: official = the released adapter (served). synthscope = r3e0, the best SynthScope-trained checkpoint by the pre-registered
    # non-benchmark selection rule (the paper's recipe + DDA-style augmentation, stage-1 epoch 0; jobs 67199 / 67200, tags
    # cure_trained_r3e0_*): partially reproduces the paper (4 of 8 comparable benchmarks; mean acc 85.15 vs 90.10). The recipe's
    # last epoch (tags cure_trained_*, job 66721) and the other runs are in models/image/cure/README.md.
    ("cure", "AIGIBench"):               {"official": {"map": 97.0, "acc": 92.85, "auroc": 97.48}, "synthscope": {"map": 96.72, "acc": 91.12, "auroc": 97.1}},
    ("cure", "UniversalFakeDetect"):     {"official": {"map": 99.19, "acc": 93.94}, "synthscope": {"map": 98.73, "acc": 93.89, "auroc": 98.31}},
    ("cure", "ForenSynths"):             {"official": {"map": 94.05, "acc": 81.95}, "synthscope": {"map": 97.22, "acc": 89.36, "auroc": 96.58}},
    ("cure", "GenImage"):                {"official": {"map": 97.3, "acc": 85.18}, "synthscope": {"map": 97.56, "acc": 86.22, "auroc": 97.59}},
    ("cure", "RealChain"):               {"official": {"map": 87.39, "acc": 79.69, "auroc": 85.47}, "synthscope": {"map": 83.67, "acc": 72.75, "auroc": 84.7}},
    ("cure", "EvalGEN"):                 {"official": {"map": 99.86, "acc": 98.14, "auroc": 99.66}, "synthscope": {"map": 99.47, "acc": 93.32, "auroc": 98.85}},
    ("cure", "SynthWildX"):              {"official": {"map": 95.61, "acc": 92.69, "auroc": 96.5}, "synthscope": {"map": 97.12, "acc": 91.76, "auroc": 97.09}},
    ("cure", "WildRF"):                  {"official": {"map": 99.13, "acc": 95.89, "auroc": 99.14}, "synthscope": {"map": 99.3, "acc": 95.58, "auroc": 99.25}},
    ("cure", "BFree-Online"):            {"official": {"map": 99.06, "acc": 91.64, "auroc": 98.08}, "synthscope": {"map": 89.48, "acc": 71.19, "auroc": 79.51}},
    ("cure", "RRDataset"):               {"official": {"map": 90.4, "acc": 82.04, "auroc": 88.88}, "synthscope": {"map": 84.91, "acc": 73.46, "auroc": 85.32}},
    ("cure", "AIGCDetect"):              {"official": {"map": 98.08, "acc": 89.3, "auroc": 98.02}, "synthscope": {"map": 98.59, "acc": 92.01, "auroc": 98.38}},
    # DDA: synthscope = trained in SynthScope with the official recipe (experiments/image/dda.sh; job 267042, eval 267832).
    ("dda", "SynthWildX"):               {"official": {"map": 96.47, "acc": 90.8, "auroc": 96.4}, "synthscope": {"map": 96.99, "acc": 88.0, "auroc": 96.88}},
    ("dda", "WildRF"):                   {"official": {"map": 96.76, "acc": 90.2, "auroc": 96.14}, "synthscope": {"map": 97.83, "acc": 90.56, "auroc": 97.62}},
    ("dda", "BFree-Online"):             {"official": {"map": 99.41, "acc": 94.98, "auroc": 98.86}, "synthscope": {"map": 99.41, "acc": 94.05, "auroc": 98.82}},
    ("dda", "GenImage"):                 {"official": {"map": 97.74, "acc": 89.37, "auroc": 98.21}, "synthscope": {"map": 98.07, "acc": 91.35, "auroc": 98.42}},   # fakes JPEG q96
    ("dda", "ForenSynths"):              {"official": {"map": 91.13, "acc": 81.43, "auroc": 92.11}, "synthscope": {"map": 92.8, "acc": 80.79, "auroc": 93.7}},   # fakes JPEG q96
    ("dda", "AIGCDetect"):               {"official": {"map": 96.35, "acc": 87.84, "auroc": 96.65}, "synthscope": {"map": 96.93, "acc": 89.58, "auroc": 96.95}},   # fakes JPEG q96
    # EvalGEN: acc = mean FAKE accuracy (the paper's metric); mAP/AUROC are against the MSCOCO val2017 reals.
    ("dda", "EvalGEN"):                  {"official": {"map": 99.93, "acc": 96.86, "auroc": 99.85}, "synthscope": {"map": 99.89, "acc": 96.79, "auroc": 99.76}},
    ("dda", "RealChain"):                {"official": {"map": 76.46, "acc": 67.23, "auroc": 74.97}, "synthscope": {"map": 74.72, "acc": 66.76, "auroc": 72.79}},
    ("dda", "RRDataset"):                {"official": {"map": 85.18, "acc": 75.99, "auroc": 81.74}, "synthscope": {"map": 85.81, "acc": 77.19, "auroc": 83.1}},
    # Effort: GenImage and the in-the-wild sets = the official GenImage-SD1.4 checkpoint. acc = mean per-subset balanced accuracy.
    # UniversalFakeDetect (the paper's ProGAN-trained model; no checkpoint released): synthscope = trained in SynthScope with
    # the official recipe (experiments/image/effort_ufd.sh; job 276492, iteration 18000 = the official selection; eval job 278691,
    # tag effort_ufd_step18000_ufd19), 19 subsets, acc at 0.5.
    # MoE-JEPA: official SID-Set checkpoint = official; synthscope = trained in SynthScope with the official recipe
    # (experiments/image/moejepa.sh; train job 306867, epoch 17 by validation accuracy; eval job 308201, tags moejepa_trained_*).
    # SID-Set acc = 3-way accuracy (the paper's metric, bf16 as the official test; tags moejepa_sidset_3way, moejepa_trained_sidset_3way)
    # with the binary mAP/AUROC (moejepa_sidset, moejepa_trained_sidset); the rest: balanced acc at 0.5.
    ("moejepa", "SID-Set"):              {"official": {"map": 99.47, "acc": 96.37, "auroc": 99.41}, "synthscope": {"map": 99.51, "acc": 96.52, "auroc": 99.45}},
    ("moejepa", "RRDataset (released"):  {"official": {"map": 65.09, "acc": 59.67, "auroc": 64.17}, "synthscope": {"map": 64.1, "acc": 58.98, "auroc": 61.93}},
    ("moejepa", "SynthWildX"):           {"official": {"map": 83.81, "acc": 73.66, "auroc": 80.35}, "synthscope": {"map": 81.19, "acc": 70.97, "auroc": 76.84}},
    ("moejepa", "WildRF"):               {"official": {"map": 77.06, "acc": 68.19, "auroc": 73.5}, "synthscope": {"map": 76.58, "acc": 68.46, "auroc": 73.05}},
    ("moejepa", "BFree-Online"):         {"official": {"map": 91.79, "acc": 57.99, "auroc": 85.22}, "synthscope": {"map": 93.83, "acc": 70.26, "auroc": 86.94}},
    ("moejepa", "EvalGEN"):              {"official": {"map": 92.77, "acc": 70.85, "auroc": 86.43}, "synthscope": {"map": 94.02, "acc": 71.71, "auroc": 87.93}},
    ("moejepa", "RealChain"):            {"official": {"map": 71.74, "acc": 66.39, "auroc": 73.22}, "synthscope": {"map": 69.98, "acc": 64.27, "auroc": 71.27}},
    ("effort", "UniversalFakeDetect"):   {"synthscope": {"map": 99.2, "acc": 94.81, "auroc": 99.04}},
    ("effort", "GenImage"):              {"official": {"map": 99.37, "acc": 89.83, "auroc": 99.48}},
    ("effort", "SynthWildX"):            {"official": {"map": 61.2, "acc": 56.69, "auroc": 63.57}},
    ("effort", "WildRF"):                {"official": {"map": 81.11, "acc": 71.36, "auroc": 78.64}},
    ("effort", "BFree-Online"):          {"official": {"map": 96.45, "acc": 67.75, "auroc": 94.79}},
    ("effort", "EvalGEN"):               {"official": {"map": 99.55, "acc": 92.16, "auroc": 99.16}},
    ("effort", "RealChain"):             {"official": {"map": 60.38, "acc": 50.56, "auroc": 64.22}},
    ("effort", "RRDataset"):             {"official": {"map": 69.78, "acc": 64.59, "auroc": 68.6}},
    # B-Free: the official checkpoint (no SynthScope-trained number). acc = mean per-subset balanced accuracy at logit 0.
    ("bfree", "SynthWildX"):             {"official": {"map": 99.02, "acc": 95.64, "auroc": 98.93}},
    ("bfree", "WildRF"):                 {"official": {"map": 98.55, "acc": 93.15, "auroc": 98.23}},
    ("bfree", "BFree-Online"):           {"official": {"map": 98.65, "acc": 91.54, "auroc": 96.93}},
    ("bfree", "RealChain"):              {"official": {"map": 74.83, "acc": 67.59, "auroc": 70.07}},
    ("bfree", "EvalGEN"):                {"official": {"map": 99.52, "acc": 95.18, "auroc": 98.94}},
    ("bfree", "RRDataset"):              {"official": {"map": 80.34, "acc": 72.33, "auroc": 74.34}},
    # D3QE: only the official checkpoint is evaluated (no SynthScope-trained number). acc = plain = balanced (balanced subsets).
    # synthscope = trained in SynthScope with the official recipe (experiments/image/d3qe.sh; job 265064, eval 265826).
    ("d3qe", "ARForensics"):             {"official": {"map": 92.22, "acc": 81.74, "auroc": 91.91}, "synthscope": {"map": 91.73, "acc": 79.83, "auroc": 91.49}},
    ("d3qe", "ForenSynths"):             {"official": {"map": 92.23, "acc": 83.45, "auroc": 90.65}, "synthscope": {"map": 91.35, "acc": 82.14, "auroc": 90.29}},
    ("d3qe", "GenImage"):                {"official": {"map": 90.94, "acc": 79.44, "auroc": 90.49}, "synthscope": {"map": 90.11, "acc": 77.01, "auroc": 89.63}},
    ("d3qe", "SynthWildX"):              {"official": {"map": 49.3, "acc": 49.58, "auroc": 45.47}},
    ("d3qe", "WildRF"):                  {"official": {"map": 63.65, "acc": 53.03, "auroc": 63.89}},
    ("d3qe", "BFree-Online"):            {"official": {"map": 68.77, "acc": 47.03, "auroc": 64.0}},
    ("d3qe", "RealChain"):               {"official": {"map": 47.24, "acc": 49.49, "auroc": 43.49}},
    ("d3qe", "EvalGEN"):                 {"official": {"map": 91.48, "acc": 62.21, "auroc": 83.94}},
    ("d3qe", "RRDataset"):               {"official": {"map": 59.25, "acc": 54.95, "auroc": 55.11}},
    # OmniAID: official checkpoints only. Mirage-Test acc = the paper's metric (4 balanced categories + Anime fake accuracy).
    ("omniaid", "GenImage (8 subsets) — GenImage-SD1.4"):   {"official": {"map": 99.02, "acc": 95.82, "auroc": 99.16}},
    ("omniaid", "AIGCDetectBenchmark (17) — GenImage-SD1.4"): {"official": {"map": 97.88, "acc": 88.87, "auroc": 98.2}},
    ("omniaid", "Mirage-Test (5 categories) — GenImage-SD1.4"): {"official": {"acc": 51.1}},
    ("omniaid", "GenImage (8 subsets) — Mirage-Train v1"):  {"official": {"map": 99.2, "acc": 97.16, "auroc": 99.12}},
    ("omniaid", "AIGCDetectBenchmark (17) — Mirage-Train v1"): {"official": {"map": 98.93, "acc": 92.88, "auroc": 98.99}},
    ("omniaid", "Mirage-Test (5 categories) — Mirage-Train v1"): {"official": {"acc": 88.39}},
    ("omniaid", "Mirage-Test (v2"):                          {"official": {"map": 96.48, "acc": 78.46, "auroc": 96.65}},
    ("omniaid", "SynthWildX (v2"):                           {"official": {"map": 95.52, "acc": 86.02, "auroc": 95.31}},
    ("omniaid", "WildRF (v2"):                               {"official": {"map": 97.28, "acc": 88.36, "auroc": 96.91}},
    ("omniaid", "BFree-Online (v2"):                         {"official": {"map": 91.7, "acc": 70.26, "auroc": 87.18}},
    ("omniaid", "RealChain (v2"):                            {"official": {"map": 84.02, "acc": 61.71, "auroc": 83.63}},
    ("omniaid", "EvalGEN (v2"):                              {"official": {"map": 96.46, "acc": 74.14, "auroc": 93.08}},
    ("omniaid", "RRDataset (v2"):                            {"official": {"map": 84.19, "acc": 71.75, "auroc": 82.32}},
    # LTF: official checkpoint only (training is not ported). The "official" slot is the SynthScope class on the full
    # official GenImage val (100,000 images; ltf_synthscope_genimage_val100k). On the 33k set the official ltf_ref
    # code gives 98.38, the same as SynthScope.
    ("ltf", "GenImage"):                 {"official": {"map": 99.86, "acc": 98.36, "auroc": 99.88}},
    # synthscope = trained in SynthScope with the paper's recipe (experiments/image/fat_former.sh; train job 277158), model_last
    # (epoch 24); evals = DAS6 job 66626 (tags fat_former_trained_last_forensynths / _ufd). DMs = the 8 UFD subsets (paper: 10).
    ("fat_former", "4-class"):           {"official": {"map": 99.7, "acc": 98.39}, "synthscope": {"map": 99.56, "acc": 97.29, "auroc": 99.42}},
    ("fat_former", "Diffusion-model"):   {"official": {"map": 98.6, "acc": 93.72}, "synthscope": {"map": 98.88, "acc": 92.09, "auroc": 98.67}},
    # synthscope = trained in SynthScope with the official recipe (experiments/image/npr.sh; job 265720, eval 265808).
    ("npr", "Table 1"):                  {"official": {"map": 94.22, "acc": 92.30}, "synthscope": {"map": 93.83, "acc": 84.09, "auroc": 94.94}},
    ("npr", "Table 2"):                  {"official": {"map": 96.49, "acc": 94.81}},
    ("npr", "Table 3"):                  {"official": {"map": 99.4, "acc": 95.03}},
    # Table 4 official = NPR.pth, the served file (npr_official_nprpth_ufd); model_epoch_last_3090.pth gives 96.69 / 93.94.
    # Tables 2, 3 and 5 were measured with model_epoch_last_3090.pth (the registry default before 2026-06-09) only.
    ("npr", "Table 4"):                  {"official": {"map": 97.16, "acc": 94.57}, "synthscope": {"map": 97.49, "acc": 88.91, "auroc": 97.23}},
    ("npr", "Table 5"):                  {"official": {"map": 83.47, "acc": 79.13}},
    # SAFE now SERVES the SynthScope-trained checkpoint (retrain v2 / model_38), which reproduces the paper.
    ("safe", "ForenSynths"):             {"official": {"map": 98.78, "acc": 96.2}, "synthscope": {"map": 97.79, "acc": 95.1}},
    ("safe", "GANGen"):                  {"official": {"map": 99.85, "acc": 99.0}},
    ("safe", "UniversalFakeDetect"):     {"official": {"map": 99.1, "acc": 95.71}, "synthscope": {"map": 98.44, "acc": 94.0}},
    ("safe", "GenImage"):                {"official": {"map": 99.32, "acc": 95.62}, "synthscope": {"map": 99.51, "acc": 95.9}},
    ("safe", "DiTFake"):                 {"synthscope": {"map": 99.96, "acc": 99.2}},
    ("safe", "DiffusionForensics"):      {"synthscope": {"map": 99.34, "acc": 91.3}},
    ("pgc", "GenImage"):                 {"official": {"map": 100.0, "acc": 99.49}, "synthscope": {"map": 97.62, "acc": 78.6}},
    # synthscope UFD / ForenSynths = the official recipe in SynthScope, step 500 (experiments/image/pgc.sh; jobs 266276, 266282, 266660).
    # official UFD / ForenSynths-8 = the served PGC_train_progan_ckpt.pth with the checkpoint load FIXED (2026-11-09), PadCenterCrop
    # eval: tags pgc_official_ufd8_fixed and (FS-8 subset of) pgc_official_forensynths13_fixed. They match the official PGC code
    # (pgc_official_eval.py: UFD 99.34 / 94.16, FS-13 96.25 / 83.73) within 0.03. Correction 2026-11-09: from 2026-06-15 to
    # 2026-11-09 the load dropped the checkpoint's rgb_stream.* tensors, trained LoRA included, so the earlier tags
    # (pgc_official_ufd8 99.17 / 83.57, FS-8 96.41 / 76.34 / 97.06, now in bench_results/_superseded/) understated accuracy.
    # GenImage / AIGIBench / CommGen15 official = official-code numbers (never affected).
    ("pgc", "UniversalFakeDetect"):      {"official": {"map": 99.35, "acc": 94.19, "auroc": 99.31}, "synthscope": {"map": 98.99, "acc": 91.96, "auroc": 98.92}},
    ("pgc", "ForenSynths"):              {"official": {"map": 97.83, "acc": 89.17, "auroc": 98.14}, "synthscope": {"map": 97.41, "acc": 85.89, "auroc": 97.63}},
    ("pgc", "AIGIBench"):                {"official": {"map": 95.36, "acc": 88.33}, "synthscope": {"map": 86.88}},
    ("pgc", "CommGen15"):                {"official": {"map": 99.26, "acc": 97.39}, "synthscope": {"map": 98.61, "acc": 66.66}},
    # SPAI serves the official weights remapped into the SynthScope class, scored at NATIVE resolution (the faithful
    # any-res path). official = that served number; synthscope = the official-recipe retrain in SynthScope, epoch 8
    # (lowest validation loss; experiments/image/spai.sh job 267192; evals jobs 273445 / 273597). Synthbuster reals = a
    # GenImage-nature proxy (200 per generator).
    ("spai", "GenImage"):                {"official": {"map": 94.22, "auroc": 94.28}, "synthscope": {"map": 94.67, "auroc": 94.77, "acc": 87.25}},
    ("spai", "Synthbuster"):             {"official": {"map": 96.75, "auroc": 96.97}, "synthscope": {"map": 95.76, "auroc": 96.37, "acc": 88.14}},
    # D3 now uses the faithful protocol (X-CLIP-B/16 + 10% edge-crop). On GenVideo, AUROC/acc are the
    # robust metrics (the mAP harness is degenerate: 10000 reals : as few as 56 fakes/generator).
    # D3 (training-free): "synthscope" = SynthScope's D3, "official" = the official D3 code end to end on the same data
    # (repro/official_evals/d3_official_eval.py). mAP = AP with real as the positive class, as the paper reports.
    ("d3", "GenVideo"):                  {"synthscope": {"map": 98.95, "auroc": 98.23, "acc": 95.68}, "official": {"map": 97.93, "auroc": 97.04}},
    ("d3", "EvalCrafter"):               {"synthscope": {"map": 99.3, "auroc": 98.62, "acc": 96.59}, "official": {"map": 98.7, "auroc": 97.81}},
    ("d3", "VideoPhy"):                  {"synthscope": {"map": 99.45, "auroc": 98.09, "acc": 95.19}, "official": {"map": 98.84, "auroc": 96.28}},
    ("d3", "VidProM"):                   {"synthscope": {"map": 92.15, "auroc": 90.86, "acc": 84.86}, "official": {"map": 84.91, "auroc": 82.83}},
    # SPLIT (training-free): the paper's metric is fake recall at fixed FPR (in the spec note); these are AP (fake positive) /
    # AUROC / acc at the calibrated threshold. synthscope = job 270384, official = official code end to end (job 270323).
    ("split", "GenVideo"):               {"synthscope": {"map": 99.79, "auroc": 99.97, "acc": 99.41}, "official": {"map": 96.12, "auroc": 99.16}},
    ("restrav", "GenVidBench"):         {"synthscope": {"map": 92.7, "auroc": 95.9, "acc": 86.87}},
    # MIRROR: the official phase-2 checkpoint (DINOv3 ViT-H+; no SynthScope-trained number). acc = mean per-subset
    # balanced accuracy at 0.5; the paper column is the README's DINOv3-H+ value. Synthbuster uses the official
    # extension-based JPEG-q96 rule (99.43 with the served decoded-format rule); UnivFakeDetect uses the official
    # code's 13-subset UnivFD list (93.81 on the paper's Table 7 list). Jobs 279513, 279527, 279550-279555.
    ("mirror", "AIGCDetect"):            {"official": {"map": 99.49, "acc": 97.39, "auroc": 99.51}},
    ("mirror", "GenImage"):              {"official": {"map": 100.0, "acc": 99.78, "auroc": 100.0}},
    ("mirror", "UnivFakeDetect"):        {"official": {"map": 97.04, "acc": 92.44, "auroc": 97.24}},
    ("mirror", "Synthbuster"):           {"official": {"map": 99.92, "acc": 99.28, "auroc": 99.96}},
    ("mirror", "EvalGEN"):               {"official": {"map": 100.0, "acc": 99.85, "auroc": 99.99}},
    ("mirror", "SynthWildX"):            {"official": {"map": 97.71, "acc": 95.08, "auroc": 98.33}},
    ("mirror", "WildRF"):                {"official": {"map": 99.8, "acc": 97.88, "auroc": 99.74}},   # official file set (no .jfif)
    ("mirror", "AIGIBench"):             {"official": {"map": 98.06, "acc": 94.98, "auroc": 98.66}},
    ("mirror", "RRDataset"):             {"official": {"map": 93.86, "acc": 86.91, "auroc": 91.98}},
    ("mirror", "BFree-Online"):          {"official": {"map": 99.78, "acc": 97.4, "auroc": 99.5}},
    ("mirror", "RealChain"):             {"official": {"map": 91.76, "acc": 81.71, "auroc": 89.96}},
    # VINA: the official VINA_DINOv3-L_140k+DDA checkpoint (no SynthScope-trained number: the training code is not released).
    # acc / mAP = the OFFICIAL metric (the _offmetric tags): per-subset pooled accuracy at 0.5 and AP, mean over subsets, as
    # the paper reports them; mauroc is the mean AUROC from the same scores: bench_eval's own, except ForenSynths and
    # ARForensics (the _offmetric files' mean over the official subsets) and GenVideo-Val (the _offmetric AUROC, pooled).
    # ARForensics = the six subsets shared with the paper (our copy has Switti, no MAR;
    # the 7-row bench_eval mean 96.88 / 99.60 is not comparable with the paper). GenImage = the full val split
    # (vina_genimage_val100k); the 1500-per-class test bundle (vina_genimage_full) is its own reference row.
    # Jobs: CPU 281654-281656, 281831; GPU 281657, DAS6 66630.
    ("vina", "ForenSynths"):             {"official": {"map": 97.8, "acc": 86.93, "auroc": 97.44}},
    ("vina", "UniversalFakeDetect"):     {"official": {"map": 99.01, "acc": 94.84, "auroc": 98.71}},
    ("vina", "DiTFake"):                 {"official": {"map": 99.95, "acc": 97.98, "auroc": 99.94}},
    ("vina", "ARForensics"):             {"official": {"map": 99.54, "acc": 96.36, "auroc": 99.38}},
    ("vina", "GenImage (8 subsets"):     {"official": {"map": 99.05, "acc": 94.74, "auroc": 98.72}},
    ("vina", "GenImage test bundle"):    {"official": {"map": 98.45, "acc": 93.29, "auroc": 97.98}},
    ("vina", "GenVideo-Val"):            {"official": {"map": 99.26, "acc": 96.86, "auroc": 99.14}},   # overall pooled ACC / AP
    ("vina", "SynthWildX"):              {"official": {"map": 96.36, "acc": 91.82, "auroc": 97.46}},
    ("vina", "WildRF"):                  {"official": {"map": 99.41, "acc": 96.12, "auroc": 99.25}},
    ("vina", "AIGIBench"):               {"official": {"map": 97.33, "acc": 92.72, "auroc": 97.6}},
    ("vina", "RRDataset"):               {"official": {"map": 92.77, "acc": 82.89, "auroc": 91.69}},
    # ReMoT (arXiv 2611.34719): the official remot-vitl16.pth only (no SynthScope-trained number: no training recipe is wired).
    # acc = the paper's group metric from repro/bench_results/remot_*.json: bench_eval's mean balanced accuracy at 0.5 per
    # subset, except EvalGEN (95.90 = the mean of the per-generator fake_acc) and Mirage-Test (84.11 = the mean of the Human /
    # Animal / Object / Scene accuracies and Anime's fake_acc; bench_eval's own mean 83.97 uses Anime's balanced accuracy);
    # mAP / mAUROC = the files' means (EvalGEN and Synthbuster against the 5,000 MSCOCO reals). GI-QF96 / AIGCB-QF96 = the
    # full val split / the 17 subsets with the fakes JPEG q96; the 1,500-per-class bundle (remot_genimage_full_jpeg96) is its
    # own reference row. Synthbuster uses MSCOCO reals, not the paper's RAISE-1k (the spec marks it "reference"). Chameleon not
    # run. Jobs 305760, 305799, 305854, 305935.
    ("remot", "GI-QF96"):                {"official": {"map": 98.24, "acc": 92.31, "auroc": 97.91}},
    ("remot", "GenImage 1,500-per-class"): {"official": {"map": 97.44, "acc": 90.3, "auroc": 96.95}},
    ("remot", "AIGCB-QF96"):             {"official": {"map": 95.95, "acc": 89.05, "auroc": 95.53}},
    ("remot", "EvalGEN"):                {"official": {"map": 99.79, "acc": 95.9, "auroc": 99.61}},
    ("remot", "Synthbuster"):            {"official": {"map": 98.45, "acc": 97.39, "auroc": 99.61}},
    ("remot", "Mirage-Test"):            {"official": {"map": 86.66, "acc": 84.11, "auroc": 90.66}},
    ("remot", "SynthWildX"):             {"official": {"map": 95.71, "acc": 90.0, "auroc": 96.68}},
    ("remot", "WildRF"):                 {"official": {"map": 98.34, "acc": 94.17, "auroc": 98.97}},
    # PROBE (ICML'26): the two official checkpoints (probe = DINOv2 ViT-L/14 with registers, probe_resnet = ResNet-50); no
    # SynthScope-trained number (the training code is not released). acc / mAP / mauroc = bench_eval means over the paper's
    # subsets (repro/bench_results/<key>_<benchmark>.json; acc = mean balanced accuracy at 0.5 = the paper's metric).
    # GenImage = the full val split (100,000 images) with all fakes JPEG q96 as in the paper. Synthbuster uses 5000 MSCOCO
    # reals, NOT the paper's RAISE-1k (the spec marks it "reference": not like-for-like). AIGI-Bench = CommunityAI + SocialRF
    # only. Chameleon and AIGI-Quality-Paradox were not run (no loader). Jobs DAS6 66753, 66755, 66790.
    ("probe", "GenImage (8 subsets"):    {"official": {"map": 99.77, "acc": 97.47, "auroc": 99.8}},
    ("probe", "Synthbuster"):            {"official": {"map": 99.64, "acc": 98.2, "auroc": 99.93}},
    ("probe", "SynthWildX"):             {"official": {"map": 98.8, "acc": 97.3, "auroc": 99.18}},
    ("probe", "WildRF"):                 {"official": {"map": 99.36, "acc": 96.92, "auroc": 99.26}},
    ("probe", "AIGI-Bench"):             {"official": {"map": 96.46, "acc": 89.88, "auroc": 95.88}},
    ("probe_resnet", "GenImage (8 subsets"): {"official": {"map": 86.69, "acc": 78.38, "auroc": 84.81}},
    ("probe_resnet", "Synthbuster"):     {"official": {"map": 85.23, "acc": 83.75, "auroc": 95.88}},
    ("probe_resnet", "SynthWildX"):      {"official": {"map": 83.88, "acc": 75.2, "auroc": 82.8}},
    ("probe_resnet", "WildRF"):          {"official": {"map": 89.45, "acc": 81.63, "auroc": 85.76}},
    ("probe_resnet", "AIGI-Bench"):      {"official": {"map": 79.8, "acc": 70.44, "auroc": 77.55}},
    # NS-Net (IEEE TMM'26): the official checkpoint (no SynthScope-trained number). acc / mAP = the paper's aggregates recomputed
    # by repro/ns_net/compare.py from repro/bench_results/ns_net_*.json (bench_eval, batch 32, threshold 0.5; acc = (R.Acc + F.Acc)/2):
    # UFD = mean of the 8 subsets; AIGCDetect = Table I mAcc over 18 columns (R.Acc + 17 F.Acc, Deepfake from CNNDetection, the extra
    # sd_xl folder excluded) and Table II mAP; AIGIBench = Table IV Average (Real + 15 F.Acc); ARForensics = mean of the 7 subsets.
    # AUROC = the bench_eval mean over the same subsets (UFD, ARForensics only).
    ("ns_net", "UniversalFakeDetect"):   {"official": {"map": 99.86, "acc": 98.46, "auroc": 99.81}},
    ("ns_net", "AIGCDetectBenchmark"):   {"official": {"map": 99.19, "acc": 93.17}},
    ("ns_net", "AIGIBench"):             {"official": {"acc": 87.03}},
    ("ns_net", "ARForensics"):           {"official": {"map": 99.68, "acc": 98.33, "auroc": 99.54}},
    ("stall", "GenVideo"):               {"synthscope": {"map": 82.38, "auroc": 83.51, "acc": 56.88}},
    ("stall", "VideoFeedback"):          {"synthscope": {"map": 83.07, "auroc": 85.1, "acc": 62.12}},
    ("stall", "ComGenVid"):              {"synthscope": {"map": 82.59, "auroc": 84.0, "acc": 57.34}},
    # WaveRep (NeurIPS'25): the two official checkpoints (waverep = G1, the paper's single-generator model; waverep_g4 = four
    # generators); no SynthScope-trained number (no training code). acc / mAP / mauroc = bench_eval_video means (repro/bench_results/
    # <key>_<set>.json; acc = balanced accuracy at logit 0 = the paper's metric, mAP = AP with fake positive). The "paper's 8" row is the
    # mean over the paper's 8 GenVideo columns (Crafter, Gen2, HotShot, LaVie, ModelScope, MorphStudio, Show-1, MoonValley) of
    # <key>_genvideo_full.json per_generator acc / auroc; the other rows are zero-shot references (no paper number).
    # Jobs: IVI 285376_0 / 285390_3-4 / 285389_2 / 285886_2, DAS6 67328 / 67404, aggregation 286053 / 286059.
    ("waverep", "GenVideo-Val, the paper's 8"): {"official": {"acc": 90.3, "auroc": 95.73}},
    ("waverep", "GenVideo-Val full"):      {"official": {"map": 79.85, "acc": 86.87, "auroc": 92.13}},
    ("waverep", "GenVideo-Val --limit"):   {"official": {"map": 89.81, "acc": 86.62, "auroc": 92.09}},
    ("waverep", "VideoPhy"):               {"official": {"map": 93.21, "acc": 90.0, "auroc": 96.54}},
    ("waverep", "VidProM"):                {"official": {"map": 98.11, "acc": 89.85, "auroc": 98.06}},
    ("waverep", "EvalCrafter"):            {"official": {"map": 96.93, "acc": 92.84, "auroc": 97.17}},
    ("waverep_g4", "GenVideo-Val, the paper's 8"): {"official": {"acc": 96.3, "auroc": 99.05}},
    ("waverep_g4", "GenVideo-Val full"):   {"official": {"map": 88.88, "acc": 93.28, "auroc": 96.69}},
    ("waverep_g4", "GenVideo-Val --limit"): {"official": {"map": 94.47, "acc": 92.65, "auroc": 96.53}},
    ("waverep_g4", "VideoPhy"):            {"official": {"map": 98.2, "acc": 95.73, "auroc": 99.29}},
    ("waverep_g4", "VidProM"):             {"official": {"map": 99.29, "acc": 95.8, "auroc": 99.25}},
    ("waverep_g4", "EvalCrafter"):         {"official": {"map": 99.19, "acc": 96.55, "auroc": 99.29}},
    # NSG-VD (NeurIPS'25): the three official MMD-MP checkpoints (nsg_vd = standard-SEINE-mp, paper Table 2; nsg_vd_pika = Table 1;
    # nsg_vd_unbalance = Table 3); no SynthScope-trained number. acc / auroc here are the OFFICIAL metrics (test_dMMD.py: pooled
    # accuracy over real + fake at the statistic > 1, AUROC of the raw statistic; 10-generator means) from
    # repro/nsg_vd_benchmark_genvideo_val.json, NOT bench_eval_video's balanced accuracy. "synthscope" = the served path
    # (bench_eval_video), "official" = the unmodified official code on our data (as D3). "released-CSV protocol" = 500 per generator,
    # Sora 51 + 56 (checkpoints.<ckpt>.L500; the "paper" column of that row is the authors' released CSV, not the paper). "paper Table N"
    # = L120, the paper's own protocol (authors, 2026-11-13: 120 + 120 per generator, Sora 56 + 56, ffmpeg 4.2.2; Sora has 51 fakes here), NOT reproduced. The three
    # zero-shot rows are nsg_vd only (--limit 1000, zero_shot.<set> all_reals). Jobs: SynthScope 286440-286442 / 286717-286719,
    # official code 286533 / 286716 (frames 286532).
    ("nsg_vd", "GenVideo-Val, released-CSV protocol"): {"synthscope": {"acc": 88.96, "auroc": 97.5}, "official": {"acc": 89.22, "auroc": 97.51}},
    ("nsg_vd", "GenVideo-Val, paper Table 2"): {"synthscope": {"acc": 86.52, "auroc": 97.18}, "official": {"acc": 86.9, "auroc": 97.16}},
    ("nsg_vd_pika", "GenVideo-Val, released-CSV protocol"): {"synthscope": {"acc": 89.15, "auroc": 96.75}, "official": {"acc": 89.42, "auroc": 96.69}},
    ("nsg_vd_pika", "GenVideo-Val, paper Table 1"): {"synthscope": {"acc": 89.75, "auroc": 97.01}, "official": {"acc": 89.71, "auroc": 96.88}},
    ("nsg_vd_unbalance", "GenVideo-Val, released-CSV protocol"): {"synthscope": {"acc": 90.47, "auroc": 96.9}, "official": {"acc": 90.37, "auroc": 96.83}},
    ("nsg_vd_unbalance", "GenVideo-Val, paper Table 3"): {"synthscope": {"acc": 91.23, "auroc": 96.39}, "official": {"acc": 91.27, "auroc": 96.26}},
    ("nsg_vd", "VidProM"): {"synthscope": {"acc": 86.8, "auroc": 95.49}},
    ("nsg_vd", "VideoPhy"): {"synthscope": {"acc": 83.17, "auroc": 97.88}},
    ("nsg_vd", "EvalCrafter"): {"synthscope": {"acc": 86.47, "auroc": 97.79}},
    # Veritas++ (Tan et al., arXiv 2607.27113): official weights only, inference only, greedy decoding, no SynthScope-trained number.
    # "official" = the official weights through SynthScope. Every value traces to repro/vlm_bench/comparison.json (results/<bench>/
    # veritaspp*.json; logs repro/logs/vpp_*.out). WildRF = FULL data (2,503 images, results/wildrf/veritaspp__full*.json); RealChain
    # and EvalGEN = 500/1,008-image SUBSETS (status forced to "reference" by the spec; EvalGEN is the fakes-only accuracy, our inference
    # of the paper's metric, balanced 99.10); the last row is the unweighted mean of the 15 subsampled benchmark accuracies / AUROCs.
    ("veritaspp", "WildRF"): {"official": {"acc": 95.65}},
    ("veritaspp", "RealChain"): {"official": {"acc": 82.74}},
    ("veritaspp", "EvalGEN"): {"official": {"acc": 98.2}},
    ("veritaspp", "15 held benchmarks"): {"official": {"acc": 84.7, "auroc": 91.33}},
    # Align, Don't Blend, VLM branch (Chen et al., arXiv 2512.06746), measured with the upstream f4b4794 request (before the cf168db
    # sync; not rerun on these subsets): the official LoRA adapter only, inference only, greedy (the
    # official decoding), no SynthScope-trained number. The paper's detector is VLM OR the DDA pixel expert (adb_full, below) and
    # the paper prints no VLM-only number, so the spec gives no paper number and every row is "reference". Every value traces to
    # repro/vlm_bench/comparison.json (paper_comparison.adb_vlm / subset_means.adb_vlm; results/<bench>/adb_vlm*.json; logs
    # repro/logs/adb_ivi_*.out). WildRF = FULL data (2,503 images, results/wildrf/adb_vlm__full*.json); BFree-Online = 269 real +
    # 500 fake subset; AIGI-Bench = the CommunityAI + SocialRF slices of the subset (20 + 20 each); GenImage / AIGCDetect = subsets
    # with the fakes JPEG q96 (adb_vlm__jpegfakes96.json; the official protocol since upstream cf168db); the last row is the
    # unweighted mean of the 15 subsampled benchmark accuracies / AUROCs. CO-SPY in-the-wild is not held (no entry).
    # WildRF: the cf168db request on the same 2,503 images (repro/adb_full/vlm_cf168db/wildrf/adb_vlm__full__*.json, job 301129;
    # the per-platform means of their RESULT lines); the f4b4794 93.98 / 98.78 is in the note.
    ("adb_vlm", "WildRF"): {"official": {"acc": 95.96, "auroc": 99.08}},
    ("adb_vlm", "BFree-Online"): {"official": {"acc": 87.96, "auroc": 98.36}},
    ("adb_vlm", "AIGI-Bench"): {"official": {"acc": 82.5}},
    ("adb_vlm", "GenImage"): {"official": {"acc": 65.97, "auroc": 79.18}},
    ("adb_vlm", "AIGCDetectBenchmark"): {"official": {"acc": 63.92, "auroc": 70.55}},
    ("adb_vlm", "15 held benchmarks"): {"official": {"acc": 76.58, "auroc": 84.11}},
    # Align, Don't Blend, FULL method (adb_full = adb_vlm OR dda, the official rule of predict.py @ cf168db): official weights only,
    # no SynthScope-trained number. Every value traces to repro/adb_full/paper_comparison.json, the *_cf168db rows (results/<row>.json;
    # fusion log repro/logs/adb_full_fuse.out; VLM logs adbsync_301129*.out, job 301129, VLM bf16 greedy on RTX A5000 with the
    # cf168db request; dda per-image logs adbfull_bench_297122.out / adbfull_gi10k_297930.out / adbsync_301129.out). WildRF and
    # AIGI-Bench = the paper's full data (2,503; 18,000); BFree-Online = the 807 held of 1,111; GenImage = the first 625 + 625 per
    # generator (10,000); AIGCDetect = the first 100 + 100 per generator (3,400); both fakes JPEG q96 (the official tools/jpeg96.py;
    # samples, "reference" by the spec).
    ("adb_full", "WildRF"): {"official": {"acc": 93.01, "auroc": 99.47}},
    ("adb_full", "BFree-Online"): {"official": {"acc": 96.84, "auroc": 99.41}},
    ("adb_full", "AIGI-Bench"): {"official": {"acc": 89.22, "auroc": 98.03}},
    ("adb_full", "GenImage"): {"official": {"acc": 88.86, "auroc": 96.47}},   # 10,000 images (625 + 625 per generator)
    ("adb_full", "AIGCDetectBenchmark"): {"official": {"acc": 84.76, "auroc": 92.93}},   # 3,400 images (100 + 100 per generator)
    # FakeVLM (Wen et al., NeurIPS'25, arXiv 2503.14905): the official weights only, inference only, greedy (the official
    # decoding), no SynthScope-trained number. None of the paper's benchmarks (FakeClue, LOKI, DMimage, DD-VQA, FF++) is held,
    # so those rows are "missing" (no entry) and the two rows below are "reference". GenImage is IN-DISTRIBUTION (FakeClue
    # contains GenImage images): the first row is the unweighted mean of the other 14 subsampled benchmarks
    # (subset_means.fakevlm.held_out), the second the mean of all 15 (subset_means.fakevlm), both in
    # repro/vlm_bench/comparison.json (results/<bench>/fakevlm.json; logs repro/logs/fakevlm_bench_293884/293885.out).
    ("fakevlm", "14 held-out benchmarks"): {"official": {"acc": 84.15, "auroc": 91.16}},
    ("fakevlm", "15 held benchmarks"): {"official": {"acc": 85.19, "auroc": 91.74}},
    # WeVisForensics (arXiv 2611.21373): the official adapters + code only, inference only, greedy, audio off, no SynthScope-trained
    # number. "official" = the official release through SynthScope's runner. Every value traces to repro/video_agent_bench/
    # comparison.json (paper_comparison.<bench>.ours_subsample.acc for GB / GB++, subset_means.held4 / all6 .wevis; results/<bench>/
    # wevis.json; logs repro/logs/wevis_wevis_w0_295637.out / w1_295640.out). GB / GB++ = 40% subsamples of every folder (1,260 / 800
    # clips), pooled one-row-per-clip accuracy (the paper's metric), and IN-DISTRIBUTION (GenBuster-200K is in its training data):
    # the paper values (97.7 / 97.5) are inside our 95% Wilson intervals. The held-out headline is the "4 held subsets" row
    # (rank 7 of 9); the "6 subsets" row averages in the in-distribution GenBuster sets. MintVid and AgenticCue are not held.
    ("wevis", "GenBuster-Bench (GB)"): {"official": {"acc": 97.3}},
    ("wevis", "GenBuster-Bench++ (GB++"): {"official": {"acc": 97.88}},
    ("wevis", "4 held subsets"): {"official": {"acc": 85.59, "auroc": 90.23}},
    ("wevis", "6 subsets including"): {"official": {"acc": 89.29, "auroc": 92.61}},
    # synthscope = trained in SynthScope with the reconstructed recipe at native resolution (experiments/image/vib_net.sh;
    # job 267846, eval 267928): 15 generators (7 GenImage + 8 ForenSynths GANs), registry vib_net_official.
    ("vib_net", "Diffusion-source (SDv1.4-trained)"):        {"synthscope": {"map": 94.08, "acc": 85.22}},
    ("co_spy", "In-the-wild"): {},   # genuinely not evaluated (prevents the "Co-Spy-Bench" substring collision)
}

# Narrow label overrides applied after status_for (which stays unchanged for every other detector):
# (model, exact benchmark label) -> status.
# MIRROR RRDataset: 86.91 vs the README's 88.3 is 1.39 short, about 6x MIRROR's other deviations (all within 0.25), but
# inside the generic +-2.0 tolerance, which would label it "official". Every doc calls it short, so the site does too.
# VINA SynthWildX and WildRF: the paper prints per-subset values only; SynthScope is below it on both (and the unmodified
# official eval.py gives the same scores on our files, so the gap is the data). The means of the printed values (92.8,
# 97.13) are within the generic +-2.0 tolerance, which would label them "official".
# NSG-VD Tables 1 and 3, under the authors' protocol (L120, confirmed 2026-11-13; the SEINE Table 2 row reproduces and needs no
# override). The tolerance is one-sided (ours >= paper - TOL) and checks only acc and AUROC, so a number ABOVE the paper counts as
# reproduced. Table 1: acc and AUROC are within tolerance, but recall is +8.65 above the paper, so it is not a reproduction.
# Table 3: recall is +5.45 and acc +2.11 above the paper, so it is not a reproduction either.
STATUS_OVERRIDE = {("mirror", "RRDataset (pooled folder)"): "below",
                   ("vina", "SynthWildX (dalle3 / firefly / midjourney_v5)"): "below",
                   ("vina", "WildRF (facebook / reddit / twitter)"): "below",
                   ("nsg_vd_pika", "GenVideo-Val, paper Table 1 (120 per generator; L120, Sora 56 + 51) vs the released checkpoints"): "below",
                   ("nsg_vd_unbalance", "GenVideo-Val, paper Table 3 (120 per generator; L120, Sora 56 + 51) vs the released checkpoints"): "below"}

# Tolerance (percentage points) for calling a number a reproduction of the paper.
TOL = {"map": 2.0, "acc": 2.0, "auroc": 2.5}

LAB = {"map": "mAP", "acc": "acc", "auroc": "AUROC"}


def paper_metrics(d):
    """Normalize a paper_number dict to {map,acc,auroc} in PERCENT (fractions like 0.80 -> 80)."""
    out = {}
    if not isinstance(d, dict):
        return out
    for k, v in d.items():
        if not isinstance(v, (int, float)):
            continue
        kl = k.lower()
        val = v * 100 if 0 < v <= 1.0 else v
        if "auc" in kl or "auroc" in kl:
            out.setdefault("auroc", val)
        elif kl == "acc" or kl.startswith("acc") or "_acc" in kl:
            out.setdefault("acc", val)
        elif "ap" in kl or "map" in kl:
            out.setdefault("map", val)
    return out


def cmp_ok(ours, pm):
    """True/False if ours reproduces the paper on every shared metric; None if not comparable."""
    shared = [m for m in ("map", "acc", "auroc") if m in ours and m in pm]
    if not shared:
        return None
    return all(ours[m] >= pm[m] - TOL[m] for m in shared)


def fmt_paper(d):
    if not isinstance(d, dict):
        return "—" if d in (None, "") else str(d)
    parts = [f"{k}={v}" for k, v in d.items()
             if k != "note" and v not in (None, "") and not isinstance(v, (dict, list))]
    return " / ".join(parts) if parts else "—"


def has_paper_number(d):
    if not isinstance(d, dict):
        return d not in (None, "")
    return any(k != "note" and v not in (None, "") and not isinstance(v, (dict, list))
               for k, v in d.items())


def fmt_ours(d):
    if not d:
        return ""
    return " / ".join(f"{LAB[k]}={d[k]}" for k in ("map", "acc", "auroc") if k in d)


def combined(synthscope, official):
    a, o = fmt_ours(synthscope), fmt_ours(official)
    if a and o:
        return f"SynthScope {a} · official {o}"
    if o:
        return f"{o} (official wts)"
    return a


NOTE_MAX = 400


def clip_note(note, limit=NOTE_MAX):
    """``note`` cut at a word boundary within ``limit`` characters, with an ellipsis (never ends mid-number)."""
    if len(note) <= limit:
        return note
    return note[:limit - 1].rsplit(" ", 1)[0].rstrip(",;:( ") + "\u2026"


def match_val(model, name):
    """Return (synthscope, official, matched_substr) for the best VAL hit. A prefix match wins over a
    mid-string match (so 'In-the-wild (Co-Spy-Bench ...)' matches the In-the-wild entry, not Co-Spy-Bench)."""
    best = None  # (is_prefix, len, sub, v)
    nl = name.lower()
    for (m, sub), v in VAL.items():
        if m == model and sub.lower() in nl:
            cand = (nl.startswith(sub.lower()), len(sub), sub, v)
            if best is None or cand[:2] > best[:2]:
                best = cand
    if not best:
        return {}, {}, None
    return best[3].get("synthscope", {}), best[3].get("official", {}), best[2]


def status_for(name, paper, synthscope, official, spec_status):
    """reproduced = SynthScope-trained matches paper; official = official-weights-in-SynthScope matches paper
    (SynthScope-trained number shown alongside where attempted); below = neither; reference = paper gives
    no number for this cross-dataset; missing = not evaluated. Falls back to the spec's label only
    when the paper metric keys are not numerically comparable (e.g. ReStraV's nested per-split dicts), and keeps
    the spec's "reference" when it says our data or protocol differs from the paper's (not like-for-like)."""
    if not has_paper_number(paper):
        return "reference" if (synthscope or official) else "missing"
    if not (synthscope or official):
        return "missing"
    if spec_status == "reference":               # the spec says the data/protocol differs from the paper's
        return "reference"
    pm = paper_metrics(paper)
    if not pm:                                   # paper has numbers but not in comparable keys
        return spec_status or "below"
    synthscope_ok, off_ok = cmp_ok(synthscope, pm), cmp_ok(official, pm)
    if synthscope_ok:
        return "reproduced"
    if off_ok:
        return "official"
    if synthscope_ok is None and off_ok is None:       # neither comparable -> trust the spec
        return spec_status or "below"
    return "below"


out = {}
audit = []
for f in sorted(glob.glob(f"{ROOT}/repro/benchmark_specs/*.json")):
    d = json.load(open(f))
    model = d.get("model")
    rows = []
    for b in d.get("benchmarks", []):
        name = b.get("name", "") or ""
        paper = b.get("paper_number")
        spec_status = b.get("our_status", "")
        synthscope, official, sub = match_val(model, name)
        status = status_for(name, paper, synthscope, official, spec_status)
        status = STATUS_OVERRIDE.get((model, name), status)
        on = b.get("our_number")
        note = ""
        if isinstance(on, dict) and on.get("note"):
            note = on["note"]
        else:
            note = (b.get("gap_cause") or b.get("dataset_source") or "")
        rows.append({
            "benchmark": name,
            "metric": b.get("metric", ""),
            "paper": fmt_paper(paper),
            "ours": combined(synthscope, official),
            "ours_synthscope": fmt_ours(synthscope),
            "ours_official": fmt_ours(official),
            "status": status,
            "note": clip_note(note),
        })
        audit.append((model, name[:38], fmt_paper(paper)[:22],
                      (fmt_ours(synthscope) or "-")[:22], (fmt_ours(official) or "-")[:22],
                      f"{spec_status}->{status}"))
    out[model] = rows

json.dump(out, open(f"{ROOT}/interface/backend/repro_full.json", "w"), indent=2)
n = sum(len(v) for v in out.values())
counts = {}
for v in out.values():
    for r in v:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
print(f"wrote repro_full.json: {len(out)} methods, {n} rows  status={counts}")

if "--audit" in sys.argv:
    print(f"\n{'model':10} {'benchmark':38} {'paper':22} {'SynthScope':22} {'official':22} status")
    print("-" * 140)
    for r in audit:
        print(f"{r[0]:10} {r[1]:38} {r[2]:22} {r[3]:22} {r[4]:22} {r[5]}")
