#!/usr/bin/env bash
# Session 1 (~1-2 h, mostly download). OASIS_ROOT = extracted OASIS-1 discs (uploaded dataset) or a download target.
set -e; cd /kaggle/working/aclwoa-ad
OASIS_ROOT=${OASIS_ROOT:-/kaggle/input/oasis1-discs}
KAGGLE4_ROOT=${KAGGLE4_ROOT:-/kaggle/input/alzheimers-dataset-4-class-of-images}
if [ "$DOWNLOAD" = "1" ]; then
  python -m pipeline.prepare_oasis --root /kaggle/temp/oasis --out prep/oasis --download
else
  python -m pipeline.prepare_oasis --root $OASIS_ROOT --out prep/oasis --csv ${OASIS_CSV:-$OASIS_ROOT/oasis_cross-sectional.csv}
fi
python -m pipeline.folds --data prep/oasis/oasis_slices.npz --labels prep/oasis/subjects.csv --out prep/oasis/folds_subject.csv
python -m pipeline.folds --data prep/oasis/oasis_slices.npz --labels prep/oasis/subjects.csv --out prep/oasis/folds_slice.csv --level slice
mkdir -p prep/kaggle4
python -m pipeline.prepare_kaggle4 --root $KAGGLE4_ROOT --out prep/kaggle4 --match-index prep/oasis/match_index.npz | tee prep/kaggle4/prepare_log.txt
python -m pipeline.folds --data prep/kaggle4/kaggle4_slices.npz --labels prep/kaggle4/kaggle4_meta.csv --out prep/kaggle4/folds_subject.csv
python -m pipeline.folds --data prep/kaggle4/kaggle4_slices.npz --labels prep/kaggle4/kaggle4_meta.csv --out prep/kaggle4/folds_slice.csv --level slice
echo ">>> Send me prep/oasis/qc_montage.png, prep/oasis/subjects.csv and prep/kaggle4/prepare_log.txt before continuing."
