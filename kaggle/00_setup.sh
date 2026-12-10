#!/usr/bin/env bash
# Run first in every Kaggle session (Internet ON, GPU T4 x2 or P100).
set -e
cd /kaggle/working
[ -d aclwoa-ad ] || cp -r /kaggle/input/aclwoa-ad-code/aclwoa-ad .     # code uploaded as a Kaggle dataset
pip install -q opfunu==1.0.1 skrebate nibabel timm
# carry results over from the previous session (attach previous notebook output as input "prev-results")
if [ -d /kaggle/input/prev-results/aclwoa-ad/results ]; then cp -rn /kaggle/input/prev-results/aclwoa-ad/results aclwoa-ad/; fi
if [ -d /kaggle/input/prev-results/aclwoa-ad/prep ]; then cp -rn /kaggle/input/prev-results/aclwoa-ad/prep aclwoa-ad/; fi
nvidia-smi; python -c "import torch;print(torch.__version__, torch.cuda.is_available())"
