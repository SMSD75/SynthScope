# NS-Net reproduction evidence

What is here, and how each file was produced. The paper is arXiv 2508.01248 (Tables I-V); the official code is
`HorizonTEL/NS-Net` @ 930c8aa (no licence file). The per-benchmark results are in `repro/bench_results/ns_net_*.json` and
`models/image/ns_net/README.md`.

| file | what it is |
|---|---|
| `paper_vs_synthscope.json`, `paper_vs_synthscope.txt` | the paper's Tables I-V against SynthScope's `bench_eval` results, cell by cell (tolerance 1.0 point), plus all 25 AIGIBench subsets against the authors' `log_test.log`; written by `compare.py` |
| `compare.py` | `python repro/ns_net/compare.py [tolerance=1.0] [bench_results_dir] [out_json]`; reads `repro/bench_results/ns_net_{ufd,aigcdetect,deepfake,aigibench_a,aigibench_b,arforensics}.json` and prints the tables. The paper's numbers and the official log's AIGIBench rows are typed in at the top of the file. Re-running it reproduces `paper_vs_synthscope.{json,txt}` exactly. |
| `official_bench.py` | scores a benchmark with the **official** NS-Net code on the same file lists and batch order as `bench_eval` (reals then fakes, sorted, batches of `--bs`); options for the shuffle (`--seed-mode crc32 | global`) and BLIP preprocessing (`--blip-proc pil | tv`). Needs a clone of the official repo (`NSNET_OFFICIAL_REPO`, default `./NS-Net`, checked out at 930c8aa). |
| `official_ufd_runs_summary.json` | the four official-code runs on full UFD (batch 32 crc32 shuffle + PIL BLIP, unseeded shuffle, torchvision BLIP, batch 1): protocol, per-subset results and means (the per-image scores are not kept) |
| `parity_official.py`, `parity_ours.py` | the fidelity check: the official code, then SynthScope's `SynthScopeNSNetModel` + `ns_net_views` transform, on the same 15 raw images; compare checkpoints, inputs, BLIP captions and logits |
| `parity.json` | the result of that check (688/688 tensors equal before and after the eval-mode LoRA merge; both input views bit-identical; captions identical; logits bit-identical, max \|diff\| 0.0, scored as one batch and one image at a time; the official code's own batch-of-15 vs one-at-a-time logits differ by up to 0.23, the batch-wise null space); `images[].path` lists the 15 files, relative to the dataset root |

## How they were run

Environment: the SynthScope conda env (torch 2.11, transformers 5.5.4, the OpenAI `clip` package), one RTX A5000. The
official checkpoint is `ns_net.pth` and the BLIP folder `ns_net_blip/` in `$SYNTHSCOPE_CKPT_DIR` (see
`models/image/ns_net/README.md`). The harness sets `pkg_resources.packaging = packaging` before importing the official
`clip.py` (setuptools 70 compatibility only); no official file is edited.

```bash
# benchmarks (SynthScope): one result file per run, from the repository root at commit 91e8d23; the data roots are the
# `data_root` fields of the result JSONs (ufd: --benchmark ufd; aigcdetect, arforensics and aigibench: --benchmark pergen,
# aigibench in two halves, 13 + 12 subsets, with --select <subset names>; deepfake: --benchmark forensynths --select deepfake on the CNNDetection
# test set - this deepfake command is reconstructed from the result JSON (benchmark, one generator), not from a saved command line)
python benchmark/bench_eval.py --model ns_net --bs 32 --device cuda --per-image --tag ns_net_ufd \
    --out repro/bench_results/ns_net_ufd.json --data <UFD test root> --benchmark ufd
# the paper's aggregates against the results
python repro/ns_net/compare.py 1.0
# official code on full UFD (same files and batch order as bench_eval)
export NSNET_OFFICIAL_REPO=/path/to/NS-Net
python repro/ns_net/official_bench.py --data <UFD test root> --benchmark ufd --bs 32 \
    --ckpt $SYNTHSCOPE_CKPT_DIR/ns_net.pth --blip $SYNTHSCOPE_CKPT_DIR/ns_net_blip --out official_ufd_bs32.json
# fidelity: list 15 image paths (one per line) in images.txt, then
python repro/ns_net/parity_official.py $SYNTHSCOPE_CKPT_DIR/ns_net.pth $SYNTHSCOPE_CKPT_DIR/ns_net_blip images.txt parity_official.pt
python repro/ns_net/parity_ours.py $SYNTHSCOPE_CKPT_DIR/ns_net.pth $SYNTHSCOPE_CKPT_DIR/ns_net_blip parity_official.pt parity.json
```

The bench JSONs were produced with `--per-image` and stripped of the per-image records before they were committed (each
carries a `per_image_note`). The data roots recorded in them are the staging paths of the run. AIGCDetectBenchmark has an
extra `sd_xl` folder that is not a paper column; the Deepfake column of Table I is the CNNDetection test set `deepfake`.
`official_bench.py` copies `bench_eval`'s file discovery because the official repository's `models` package shadows
SynthScope's.
