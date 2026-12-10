"""E1: CEC2017 (D=30, 50) and CEC2022 (D=20) benchmark, plus continuous ablation (E4-CEC).

Resumable and shardable: every (suite, dim, function, algorithm, run) is one job; finished jobs
are appended to results/cec/<tag>/runs_shard<k>.csv and skipped on restart.

Examples
  python -m experiments.run_cec --suite cec2017 --dim 30 --shard 0 --n-shards 4 --jobs 4
  python -m experiments.run_cec --suite cec2017 --dim 30 --ablation --runs 15
  python -m experiments.run_cec --smoke           # 2 functions, 2 runs, tiny budget
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aclwoa.registry import ALGORITHMS, ablation_variants_continuous, run_continuous  # noqa: E402
from experiments.cec_suite import batch, suite  # noqa: E402

FIELDS = ["suite", "dim", "func", "algo", "run", "seed", "max_fe", "fe", "error", "time_s"]


def job(suite_name, dim, func_label, algo, run, max_fe, params, out_curve_dir):
    funcs = dict(suite(suite_name, dim))
    f = funcs[func_label]
    seed = 1000 * run + 17  # identical seed per run index across algorithms (common random numbers)
    t = time.time()
    base = "ACL-WOA" if algo.startswith("ACL-WOA") else algo
    r = run_continuous(base, batch(f), dim, -100, 100, max_fe, seed, pop=30, params=params)
    err = max(r["best_f"] - f.f_global, 0.0)
    np.save(out_curve_dir / f"{suite_name}_D{dim}_{func_label}_{algo.replace('/', '_').replace(' ', '')}_r{run}.npy",
            (r["curve"] - f.f_global).astype(np.float32))
    return dict(suite=suite_name, dim=dim, func=func_label, algo=algo, run=run, seed=seed, max_fe=max_fe,
                fe=r["fe"], error=err, time_s=round(time.time() - t, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="cec2017", choices=["cec2017", "cec2022"])
    ap.add_argument("--dim", type=int, default=30)
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--fe-mult", type=int, default=10000, help="MaxFE = fe_mult * D (CEC standard: 10000)")
    ap.add_argument("--algos", default=",".join(ALGORITHMS))
    ap.add_argument("--funcs", default="all")
    ap.add_argument("--ablation", action="store_true", help="run ACL-WOA ablation variants instead")
    ap.add_argument("--variants", default=None, help="with --ablation: comma-separated subset of variant names")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--out", default="results/cec")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.runs, a.fe_mult, a.funcs = 2, 100, "F1,F10"
    labels = [l for l, _ in suite(a.suite, a.dim)]
    if a.funcs != "all":
        labels = [l for l in labels if l in a.funcs.split(",")]
    if a.ablation:
        variants = {f"ACL-WOA[{k}]": v for k, v in ablation_variants_continuous().items()
                    if a.variants is None or k in [x.strip() for x in a.variants.split(";")]}
        tag = f"ablation_{a.suite}_D{a.dim}"
    else:
        variants = {k: {} for k in a.algos.split(",")}
        tag = f"{a.suite}_D{a.dim}"
    out = Path(a.out) / tag
    (out / "curves").mkdir(parents=True, exist_ok=True)
    csv_path = out / f"runs_shard{a.shard}.csv"
    done = set()
    for p in out.glob("runs_shard*.csv"):
        with open(p) as fh:
            for row in csv.DictReader(fh):
                done.add((row["func"], row["algo"], int(row["run"])))
    max_fe = a.fe_mult * a.dim
    jobs = [(fl, al, r) for fl in labels for al in variants for r in range(a.runs)]
    jobs = [j for i, j in enumerate(jobs) if i % a.n_shards == a.shard and j not in done]
    print(f"[{tag}] shard {a.shard}/{a.n_shards}: {len(jobs)} jobs to run, MaxFE={max_fe}", flush=True)
    new = not csv_path.exists()
    with open(csv_path, "a", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        if new:
            w.writeheader()
        chunk = max(1, a.jobs * 4)
        for s in range(0, len(jobs), chunk):
            res = Parallel(n_jobs=a.jobs)(delayed(job)(a.suite, a.dim, fl, al, r, max_fe, variants[al], out / "curves")
                                          for fl, al, r in jobs[s:s + chunk])
            for row in res:
                w.writerow(row)
            fh.flush()
            print(f"  {min(s + chunk, len(jobs))}/{len(jobs)} done", flush=True)


if __name__ == "__main__":
    main()
