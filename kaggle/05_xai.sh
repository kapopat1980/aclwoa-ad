#!/usr/bin/env bash
set -e; cd /kaggle/working/aclwoa-ad
python -m pipeline.xai --data prep/oasis/oasis_slices.npz --dl results/dl/oasis --masks results/fs/oasis/e2 --out results/xai/oasis
