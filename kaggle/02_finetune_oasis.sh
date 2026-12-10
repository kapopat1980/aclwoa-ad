#!/usr/bin/env bash
# GPU. ~6-9 h on a T4 in total; resumable, so just re-run in the next session if it times out.
# With 2 GPUs run two halves in parallel:  GPU=0 PART=a bash ... &  GPU=1 PART=b bash ...
set -e; cd /kaggle/working/aclwoa-ad
export CUDA_VISIBLE_DEVICES=${GPU:-0}
D="--data prep/oasis/oasis_slices.npz --labels prep/oasis/subjects.csv"
FS="--folds prep/oasis/folds_subject.csv"; FL="--folds prep/oasis/folds_slice.csv"
O="--out results/dl/oasis"
if [ "${PART:-a}" = "a" ] || [ "$PART" = "all" ]; then
  for bb in resnet50 resnet101 convnext_tiny; do python -m pipeline.finetune $D $FS --backbone $bb --mode fs $O; done
  python -m pipeline.finetune $D $FL --backbone resnet50 --mode e2e $O          # E6 slice-level (leaky) protocol
fi
if [ "${PART:-a}" = "b" ] || [ "$PART" = "all" ]; then
  for bb in resnet50 densenet121 efficientnet_b0 convnext_tiny vit_b16; do python -m pipeline.finetune $D $FS --backbone $bb --mode e2e $O; done
fi
