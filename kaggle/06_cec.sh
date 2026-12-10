#!/usr/bin/env bash
# CPU only. Full E1 = ~175 CPU-hours at the CEC budget (10000*D). Spread over sessions/machines with
# SHARD/N; each shard writes its own CSV, so shards can run on different machines and be merged.
# Any multi-core PC works too:  JOBS=16 SHARD=0 N=1 bash kaggle/06_cec.sh
set -e; cd ${REPO:-/kaggle/working/aclwoa-ad}
J="--jobs ${JOBS:-4} --shard ${SHARD:-0} --n-shards ${N:-1}"
python -m experiments.run_cec --suite cec2022 --dim 20 $J
python -m experiments.run_cec --suite cec2017 --dim 30 $J
python -m experiments.run_cec --suite cec2017 --dim 50 $J
python -m experiments.run_cec --suite cec2017 --dim 30 --ablation --runs 15 $J
