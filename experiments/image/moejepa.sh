#!/bin/bash
# MoE-JEPA (Teglia & Amerini, arXiv 2609.16778): the official SID-Set training recipe (ALCOR-Lab-DIAG/MoE-JEPA
# train/train.py + model/model.py), reproduced with SynthScope's trainer. See conf/trainer/image/moejepa.yaml for the
# value-by-value mapping.
#   data       HF saberzl/SID_Set train (210,000) / validation (30,000), THREE classes: 0 real / 1 fully synthetic /
#              2 tampered (the official filter_sidset, which drops class 2, is never called). conf/dataset/image/sidset_train.yaml;
#              the first run lays the parquet shards out as images: append DatasetConfig.prefetch=true
#   transform  train AND validation: RandomHorizontalFlip 0.5, RandomRotation 15, ColorJitter 0.2/0.2/0.2/0.1, then the
#              V-JEPA 2 video processor; the model repeats the frame into a 4-frame clip (conf/model/image/moejepa_train.yaml)
#   model      SynthScopeMoEJEPAModel (= the official MoEJEPADeepfakeDetector): frozen V-JEPA 2 ViT-L, residual MoE (shared
#              + top-2 of 6 routed experts) in the last 3 blocks, MIL pooling, BayarConv noise stream, gated fusion, 3-way head
#   loss       plain 3-way cross-entropy: the official training_step computes an energy loss and a load-balance aux loss
#              but returns ce_only_loss, so neither is optimised (replicated deliberately; ModelConfig.train_3way)
#   optimiser  AdamW lr 1e-5, weight decay 0.05, betas (0.9, 0.999), over the trainable parameters
#   schedule   per optimizer step: linear warmup from 0 over 2 epochs (10% of 20), then cosine to 0 at the end of epoch 20
#              (HF get_cosine_schedule_with_warmup; timm's equivalent here, one-step lag)
#   batch      32 on one GPU, shuffle, drop_last=False (6,563 steps per epoch), max 20 epochs, gradient clipping norm 1.0
#   precision  bf16 autocast (the official precision="bf16-mixed"), over the whole loss computation (TrainerConfig.autocast_loss)
#   selection  model_best.pth = the first epoch with the highest three-way validation accuracy over all 30,000 images
#              (ModelCheckpoint(monitor="val/acc", mode="max", save_top_k=1)); seed 9999
#   early stop after 3 consecutive epochs without a strict improvement (EarlyStopping(monitor="val/acc", patience=3, mode="max"))
# Single GPU by default, as the official devices=[0]. NGPU > 1 splits the batch of 32 over the GPUs (per-GPU 32 / NGPU,
# synchronised BatchNorm), which is not the official setting. Plain accelerate (no DeepSpeed, whose repo config clips at
# 1.0 and changes precision handling), pinned by an explicit minimal config file + flags (ACC_ARGS), independent of the
# host's default accelerate config. A rerun with the same SAVE resumes after the last finished epoch.
# Export, then evaluate the exported checkpoint (E = best_epoch in $SAVE/val_losses.json; the SID-Set test split is
# laid out under $DATA/_sidset_test):
#   python -m models.image.moejepa.export --ckpt $SAVE/model_best.pth --out $SAVE/moejepa_sidset_trained.safetensors \
#       --epoch E --global-step $(( (E + 1) * 6563 ))                                                     (release format)
#   python repro/official_evals/moejepa_sidset_eval.py --root $DATA --ckpt $SAVE/moejepa_sidset_trained.safetensors \
#       --tag moejepa_trained_sidset_3way                                                                 (three-way, Table 1)
#   python repro/official_evals/moejepa_sidset_eval.py --root $DATA --ckpt $SAVE/moejepa_sidset_trained.safetensors \
#       --degrade jpeg95 --tag moejepa_trained_sidset_3way_jpeg95                                         (JPEG-95 check)
#   python benchmark/bench_eval.py --model moejepa --ckpt $SAVE/moejepa_sidset_trained.safetensors --dataset <name> \
#       --tag moejepa_trained_<name>                                                                      (binary benchmarks)
set -eo pipefail
export HF_HOME=${HF_HOME:-/ssdstore/ssalehi/.cache/huggingface}
export TORCH_HOME=${TORCH_HOME:-/ssdstore/ssalehi/.cache/torch}
export OMP_NUM_THREADS=1
DATA=${DATA:-/ssdstore/ssalehi/SynthScope/SIDSet}
SAVE=${SAVE:-/ssdstore/ssalehi/SynthScope/models/moejepa}
WORKERS=${WORKERS:-8}
NGPU=${NGPU:-1}
PY=${PY:-/home/ssalehi/miniconda3/envs/SynthScope/bin/python}
if (( 32 % NGPU != 0 )); then echo "NGPU must divide the batch of 32" >&2; exit 1; fi
MICRO=$((32 / NGPU))
MULTI=""; SYNC_BN=""
(( NGPU > 1 )) && MULTI="--multi_gpu" && SYNC_BN="+TrainerConfig.sync_batchnorm=true"
ACC_CFG=$(mktemp --suffix=.yaml)
trap 'rm -f "$ACC_CFG"' EXIT
DIST=MULTI_GPU; (( NGPU > 1 )) || DIST="'NO'"
cat > "$ACC_CFG" <<YAML
compute_environment: LOCAL_MACHINE
distributed_type: $DIST
downcast_bf16: 'no'
dynamo_config: {dynamo_backend: 'NO'}
gpu_ids: all
machine_rank: 0
main_training_function: main
mixed_precision: bf16
num_machines: 1
num_processes: $NGPU
rdzv_backend: static
same_network: true
use_cpu: false
YAML
ACC_ARGS="--config_file $ACC_CFG --num_machines 1 --dynamo_backend no --mixed_precision bf16 --num_processes $NGPU $MULTI"

"$(dirname $PY)/accelerate" launch $ACC_ARGS main.py \
    trainer@TrainerConfig=image/moejepa \
    model@ModelConfig=image/moejepa_train \
    dataset@DatasetConfig=image/sidset_train \
    DatasetConfig.root_dir=$DATA \
    DatasetConfig.train_batch_size=$MICRO \
    DatasetConfig.num_workers=$WORKERS \
    TrainerConfig.save_path=$SAVE \
    $SYNC_BN \
    "metrics=[multiclass_accuracy,class_accuracy]" \
    logger.name=moejepa \
    logger.mode=${LOGGER_MODE:-offline} \
    "logger.tags=[SynthScope,MoE-JEPA,sidset]" \
    "$@"
