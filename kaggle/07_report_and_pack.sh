#!/usr/bin/env bash
set -e; cd /kaggle/working/aclwoa-ad
python -m analysis.report --results results --prep prep/oasis --figures figures --tables tables
# everything except model checkpoints and large embeddings goes back to Claude
tar czf /kaggle/working/results_for_claude.tgz --exclude='*_model.pt' --exclude='*_emb.npz' \
    results tables figures prep/oasis/subjects.csv prep/oasis/qc_montage.png prep/kaggle4/kaggle4_meta.csv prep/kaggle4/prepare_log.txt \
    prep/oasis/folds_subject.csv
ls -lh /kaggle/working/results_for_claude.tgz
