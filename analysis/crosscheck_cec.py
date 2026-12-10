"""Cross-check final errors rebuilt from convergence curves against the per-run CSVs written by run_cec.py,
and summarise wall-clock time per algorithm."""
import glob, sys
from pathlib import Path
import pandas as pd, numpy as np
Z, R, T = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out = []
for tag in ["cec2017_D30", "cec2017_D50", "cec2022_D20", "ablation_cec2017_D30"]:
    raw = pd.concat(pd.read_csv(f) for f in glob.glob(str(Z / f"cec_shard*/results/cec/{tag}/runs_shard*.csv")))
    reb = pd.read_csv(R / f"cec/{tag}/runs_shard_fromcurves.csv")
    print(tag, "raw rows", len(raw), "dups", raw.duplicated(["func", "algo", "run"]).sum(), "| rebuilt rows", len(reb))
    print("  raw columns:", raw.columns.tolist())
    k = ["func", "algo", "run"]
    ecol = "error" if "error" in raw.columns else None
    m = raw.drop_duplicates(k).merge(reb, on=k, suffixes=("_raw", "_reb"))
    ec = [c for c in m.columns if c.startswith("error")]
    if len(ec) == 2:
        a, b = m[ec[0]].astype(float), m[ec[1]].astype(float)
        rel = (a - b).abs() / np.maximum(a.abs(), 1e-8)
        print(f"  matched {len(m)}; max rel diff {rel.max():.2e}; >1e-6: {(rel > 1e-6).sum()}")
        out.append(dict(suite=tag, raw_rows=len(raw), rebuilt_rows=len(reb), matched=len(m), max_rel_diff=rel.max(), n_rel_gt_1e6=int((rel > 1e-6).sum())))
    if "time_s" in raw.columns:
        t = raw.groupby("algo").time_s.agg(["mean", "std"]).sort_values("mean")
        t.round(2).to_csv(T / f"E1_time_{tag}.csv")
        if tag == "cec2017_D30": print(t.round(2).to_string())
pd.DataFrame(out).to_csv(T / "E1_crosscheck_curves_vs_runs.csv", index=False)
