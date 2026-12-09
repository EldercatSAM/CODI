#!/usr/bin/env bash
# Usage: bash scripts/train.sh {vits14|vitb14|vitl14} IMAGENET_ROOT IMAGENET_EXTRA OUTPUT_DIR [key=value ...]
#   IMAGENET_ROOT  : folder containing train/ (and val/, labels.txt)
#   IMAGENET_EXTRA : folder with the DINOv2 metadata files (entries-TRAIN.npy, class-ids-TRAIN.npy, ...)
# Extra key=value arguments override config entries, e.g. train.num_workers=8.
# The paper runs used a single node with 8 GPUs (NGPUS=8); the learning rate is scaled with the
# square root of the global batch size, so a different GPU count changes the recipe.
set -e
ARCH=$1; IMAGENET_ROOT=$2; IMAGENET_EXTRA=$3; OUTPUT_DIR=$4
shift 4
NGPUS=${NGPUS:-8}

cd "$(dirname "$0")/.."
export PYTHONPATH=$PWD:$PYTHONPATH

torchrun --standalone --nnodes=1 --nproc-per-node=${NGPUS} codi/train/train.py \
    --config-file codi/configs/train/codi_${ARCH}.yaml \
    --output-dir "${OUTPUT_DIR}" \
    train.dataset_path=ImageNet:split=TRAIN:root=${IMAGENET_ROOT}:extra=${IMAGENET_EXTRA} \
    "$@"
