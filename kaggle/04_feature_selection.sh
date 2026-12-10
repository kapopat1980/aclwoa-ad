#!/usr/bin/env bash
# GPU (k-NN fitness) + CPU (classifiers). ~8-10 h total, resumable; shard over 2 GPUs with SHARD=0/1 N=2.
set -e; cd /kaggle/working/aclwoa-ad
export CUDA_VISIBLE_DEVICES=${GPU:-0}
S="--shard ${SHARD:-0} --n-shards ${N:-1}"
for e in e2 featsets e4 replearn e5; do
  python -m pipeline.run_fs --emb results/dl/oasis --exp $e --out results/fs/oasis $S
done
