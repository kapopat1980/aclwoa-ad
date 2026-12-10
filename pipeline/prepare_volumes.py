"""Prepare whole-brain OASIS-1 volumes for the 3D end-to-end baseline.

Uses the same files and cohort as prepare_oasis.py (T88_111 *_t88_masked_gfc, MR1, CDR recorded, age >= 60,
subjects listed in subjects.csv from Phase 1).  Each volume is intensity-normalised exactly like the slices
(0.5-99.5th percentile inside the brain mask, per subject, so nothing is fitted across subjects) and
downsampled 2x by block averaging (176 x 208 x 176 -> 88 x 104 x 88).
Output: <out>/oasis_volumes.npz  X (n, 88, 104, 88) float16, subject (n,)
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from pipeline.prepare_oasis import stream_disc, find_files, load, normalise


def block_mean(v, f=2):
    s = [d - d % f for d in v.shape]
    v = v[:s[0], :s[1], :s[2]]
    return v.reshape(s[0] // f, f, s[1] // f, f, s[2] // f, f).mean(axis=(1, 3, 5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--subjects", required=True, help="subjects.csv from Phase 1")
    ap.add_argument("--out", required=True)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--discs", default="1-12")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    root.mkdir(parents=True, exist_ok=True); out.mkdir(parents=True, exist_ok=True)
    if a.download:
        lo, hi = map(int, a.discs.split("-"))
        for i in range(lo, hi + 1):
            stream_disc(i, root)
    subj = pd.read_csv(a.subjects)
    col = "subject" if "subject" in subj.columns else "ID"
    ids = subj[col].astype(str).tolist()
    vols, _ = find_files(root)
    missing = [s for s in ids if s not in vols]
    if missing:
        raise SystemExit(f"{len(missing)} cohort volumes not found, e.g. {missing[:3]}")
    X = np.stack([block_mean(normalise(load(vols[s]))).astype(np.float16) for s in ids])
    np.savez_compressed(out / "oasis_volumes.npz", X=X, subject=np.array(ids))
    print("volumes:", X.shape, X.dtype, flush=True)


if __name__ == "__main__":
    main()
