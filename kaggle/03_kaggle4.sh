#!/usr/bin/env bash
# GPU, ~3-4 h. E6 on the Kaggle 4-class data: recovered-subject split vs random slice split.
set -e; cd /kaggle/working/aclwoa-ad
export CUDA_VISIBLE_DEVICES=${GPU:-0}
D="--data prep/kaggle4/kaggle4_slices.npz --labels prep/kaggle4/kaggle4_meta.csv --out results/dl/kaggle4"
python -m pipeline.finetune $D --folds prep/kaggle4/folds_subject.csv --backbone resnet50 --mode e2e
python -m pipeline.finetune $D --folds prep/kaggle4/folds_slice.csv --backbone resnet50 --mode e2e
