"""Prepare OASIS-1 cross-sectional data.

Input  : OASIS-1 discs (extracted, or streamed from the download URLs) + oasis_cross-sectional.csv
Uses   : PROCESSED/MPRAGE/T88_111/*_t88_masked_gfc.img  (bias-field corrected, atlas-registered to
         Talairach-Tomlinson space, skull-stripped by the OASIS team; so no extra skull stripping)
         FSL_SEG/*_fseg.img (GM/WM/CSF segmentation, used only for E7 interpretation)
Output : <out>/oasis_slices.npz   X (n,224,224) uint8, seg (n,224,224) uint8, subject, z, slice_rank
         <out>/subjects.csv       one row per subject with demographics and labels
         <out>/match_index.npz    every axial slice of every subject, downsampled (Kaggle matching, E6)
         <out>/qc_montage.png     chosen slices for 8 subjects, one per row (CHECK THIS IMAGE)

Cohort (decided a priori, see Design Decisions Log):
 * MR1 sessions only (the 20 MR2 reliability re-scans are excluded: they duplicate subjects).
 * CDR must be recorded; subjects aged >= 60 only (age-matched cohort; CDR is not recorded for
   most young adults and including them would confound atrophy with age).
 * label4: CDR 0 -> 0 (non-demented), 0.5 -> 1 (very mild), 1 -> 2 (mild), 2 -> 3 (moderate)
   label3: CDR >= 1 merged (sensitivity analysis, because CDR 2 has only two subjects).
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import tarfile
import urllib.request
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
import pandas as pd

DISC_URL = "https://download.nrg.wustl.edu/data/oasis_cross-sectional_disc{}.tar.gz"
CSV_URL = "https://www.oasis-brains.org/files/oasis_cross-sectional.csv"
KEEP = re.compile(r"(T88_111/.*_t88_masked_gfc\.(img|hdr)$)|(FSL_SEG/.*_fseg\.(img|hdr)$)")


def stream_disc(i, dest: Path):
    """Stream one disc tarball and extract only the files we need (avoids storing 1.5 GB archives)."""
    url = DISC_URL.format(i)
    print(f"streaming {url}", flush=True)
    with urllib.request.urlopen(url) as resp, tarfile.open(fileobj=resp, mode="r|gz") as tf:
        for m in tf:
            if m.isfile() and KEEP.search(m.name):
                try:
                    tf.extract(m, dest, filter="data")
                except TypeError:  # Python without tarfile extraction filters
                    tf.extract(m, dest)


def find_files(root: Path):
    vols, segs = {}, {}
    for p in root.rglob("*_t88_masked_gfc.img"):
        sid = re.search(r"(OAS1_\d{4}_MR\d)", p.name).group(1)
        vols[sid] = p
    for p in root.rglob("*_fseg.img"):
        sid = re.search(r"(OAS1_\d{4}_MR\d)", p.name).group(1)
        segs[sid] = p
    return vols, segs


def load(p):
    return np.asarray(nib.load(str(p)).dataobj).squeeze().astype(np.float32)


def si_profile(mask, axis):
    other = tuple(a for a in range(3) if a != axis)
    return mask.sum(axis=other)


def detect_si(vol, axis):
    """Return True if index 0 along `axis` is inferior.
    Heuristic: the area-weighted centre of the brain lies superior to the midpoint of its extent
    (large cerebrum above, small cerebellum/brainstem below).  Always confirm with qc_montage.png."""
    prof = si_profile(vol > 0, axis).astype(float)
    nz = np.nonzero(prof)[0]
    lo, hi = nz[0], nz[-1]
    com = (prof * np.arange(prof.size)).sum() / prof.sum()
    return com > (lo + hi) / 2


def to_square(img, size=224, interp=cv2.INTER_LINEAR):
    h, w = img.shape
    s = max(h, w)
    pad = np.zeros((s, s), img.dtype)
    pad[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return cv2.resize(pad, (size, size), interpolation=interp)


def take(vol, axis, z):
    sl = np.take(vol, z, axis=axis)
    return np.rot90(sl)  # display convention; does not affect learning


def normalise(vol):
    m = vol > 0
    lo, hi = np.percentile(vol[m], [0.5, 99.5])
    out = np.clip((vol - lo) / (hi - lo + 1e-6), 0, 1)
    out[~m] = 0
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="directory with extracted discs (or download target)")
    ap.add_argument("--csv", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--download", action="store_true", help="stream discs 1-12 (accept the OASIS DUA first)")
    ap.add_argument("--discs", default="1-12")
    ap.add_argument("--n-slices", type=int, default=16)
    ap.add_argument("--band", type=float, nargs=2, default=[0.27, 0.42],
                    help="fraction of the brain's inferior->superior extent covering the medial temporal lobe")
    ap.add_argument("--axial-axis", type=int, default=2)
    ap.add_argument("--si", choices=["auto", "inferior_first", "superior_first"], default="auto")
    ap.add_argument("--min-age", type=float, default=60)
    ap.add_argument("--size", type=int, default=224)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)

    if a.download:
        lo, hi = map(int, a.discs.split("-"))
        for i in range(lo, hi + 1):
            stream_disc(i, root)
    csv = Path(a.csv) if a.csv else root / "oasis_cross-sectional.csv"
    if not csv.exists():
        urllib.request.urlretrieve(CSV_URL, csv)
    meta = pd.read_csv(csv)
    meta = meta[meta["ID"].str.endswith("_MR1")]
    meta = meta[meta["CDR"].notna() & (meta["Age"] >= a.min_age)].copy()
    meta["label4"] = meta["CDR"].map({0.0: 0, 0.5: 1, 1.0: 2, 2.0: 3}).astype(int)
    meta["label3"] = meta["label4"].clip(upper=2)

    vols, segs = find_files(root)
    meta = meta[meta["ID"].isin(vols)].reset_index(drop=True)
    print("subjects per CDR:", meta.groupby("CDR").size().to_dict(), flush=True)

    X, S, subj, zz, rank = [], [], [], [], []
    match_stack, match_subj, match_z = [], [], []
    qc = []
    for k, row in meta.iterrows():
        sid = row["ID"]
        v = load(vols[sid])
        seg = load(segs[sid]) if sid in segs else np.zeros_like(v)
        inferior_first = detect_si(v, a.axial_axis) if a.si == "auto" else a.si == "inferior_first"
        prof = si_profile(v > 0, a.axial_axis)
        nz = np.nonzero(prof)[0]
        lo_i, hi_i = nz[0], nz[-1]
        ext = hi_i - lo_i
        f0, f1 = a.band
        if inferior_first:
            zs = np.linspace(lo_i + f0 * ext, lo_i + f1 * ext, a.n_slices)
        else:
            zs = np.linspace(hi_i - f0 * ext, hi_i - f1 * ext, a.n_slices)
        zs = np.round(zs).astype(int)
        vn = normalise(v)
        for r_, z in enumerate(zs):
            X.append((to_square(take(vn, a.axial_axis, z), a.size) * 255).astype(np.uint8))
            S.append(to_square(take(seg, a.axial_axis, z).astype(np.uint8), a.size, cv2.INTER_NEAREST))
            subj.append(sid); zz.append(int(z)); rank.append(r_)
        # full axial stack, native 176x208-orientation, downsampled for Kaggle matching
        for z in range(lo_i, hi_i + 1):
            sl = take(vn, a.axial_axis, z)
            match_stack.append(cv2.resize(sl, (44, 52), interpolation=cv2.INTER_AREA).astype(np.float16))
            match_subj.append(sid); match_z.append(z)
        if k < 8:
            qc.append(np.concatenate([X[-a.n_slices + j] for j in range(0, a.n_slices, 3)], axis=1))
        meta.loc[k, "inferior_first"] = inferior_first
        meta.loc[k, "n_axial"] = ext + 1
        if k % 20 == 0:
            print(f"  {k + 1}/{len(meta)}", flush=True)

    np.savez_compressed(out / "oasis_slices.npz", X=np.stack(X), seg=np.stack(S), subject=np.array(subj),
                        z=np.array(zz), slice_rank=np.array(rank))
    np.savez_compressed(out / "match_index.npz", stack=np.stack(match_stack), subject=np.array(match_subj),
                        z=np.array(match_z))
    meta.rename(columns={"ID": "subject"}).to_csv(out / "subjects.csv", index=False)
    cv2.imwrite(str(out / "qc_montage.png"), np.concatenate(qc, axis=0))
    print("wrote", out, "| slices:", len(X), "| inferior_first fraction:", meta["inferior_first"].mean())


if __name__ == "__main__":
    sys.exit(main())
