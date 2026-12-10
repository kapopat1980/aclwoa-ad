"""Prepare the public Kaggle 4-class Alzheimer MRI dataset (no subject IDs) for leakage-aware use.

Two ways of recovering subject structure are produced:
 1. ``match``   : every Kaggle image is matched against all axial slices of all OASIS-1 subjects
                  (match_index.npz from prepare_oasis.py) by normalised cross-correlation on
                  44x52 thumbnails.  If the best correlation exceeds --match-thr the image is
                  assigned that OASIS subject ID.  This tests the hypothesis that the dataset is
                  derived from OASIS-1 (its class sizes are 32 x (100, 70, 28, 2)).
 2. ``pseudo``  : fallback without OASIS: within each class, images are clustered (average-linkage on
                  PCA thumbnails) into n_images/32 pseudo-subjects.  Approximate; reported as such.

Output: <out>/kaggle4_slices.npz (X uint8 n x 224 x 224, label4, split_orig, file) and
        <out>/kaggle4_meta.csv (file, label4, split_orig, oasis_subject, match_r, match_z, pseudo_group)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA

CLASSES = {"NonDemented": 0, "VeryMildDemented": 1, "MildDemented": 2, "ModerateDemented": 3,
           "Non_Demented": 0, "Very_Mild_Demented": 1, "Mild_Demented": 2, "Moderate_Demented": 3}


def to_square(img, size=224):
    h, w = img.shape
    s = max(h, w)
    pad = np.zeros((s, s), img.dtype)
    pad[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = img
    return cv2.resize(pad, (size, size), interpolation=cv2.INTER_LINEAR)


def zthumb(img):
    """44 x 52 (w x h) thumbnail, zero-mean unit-norm; 176x208 slices keep their aspect ratio."""
    if img.shape[0] < img.shape[1]:
        img = img.T
    t = cv2.resize(img.astype(np.float32) / 255.0, (44, 52), interpolation=cv2.INTER_AREA).ravel()
    t = t - t.mean()
    return t / (np.linalg.norm(t) + 1e-8)


def dihedral4(t):
    """identity, left-right, up-down and 180-degree versions of a flattened 52 x 44 thumbnail"""
    im = t.reshape(52, 44)
    return [im.ravel(), im[:, ::-1].ravel(), im[::-1].ravel(), im[::-1, ::-1].ravel()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="folder containing class sub-folders (any depth)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--match-index", default=None, help="match_index.npz from prepare_oasis.py")
    ap.add_argument("--match-thr", type=float, default=0.95)
    ap.add_argument("--slices-per-subject", type=int, default=32)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, X, T = [], [], []
    for p in sorted(Path(a.root).rglob("*")):
        if p.suffix.lower() not in (".jpg", ".jpeg", ".png") or p.parent.name not in CLASSES:
            continue
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        split = "test" if "test" in [q.lower() for q in p.parts] else "train"
        rows.append(dict(file=str(p.relative_to(a.root)), label4=CLASSES[p.parent.name], split_orig=split,
                         h=img.shape[0], w=img.shape[1]))
        X.append(to_square(img))
        T.append(zthumb(img))
    meta = pd.DataFrame(rows)
    T = np.stack(T).astype(np.float32)
    print("images per class:", meta.groupby("label4").size().to_dict(), "| sizes:",
          meta.groupby(["h", "w"]).size().to_dict())

    # exact duplicate check (pixel-identical images inflate any random split)
    hashes = [hash(x.tobytes()) for x in X]
    meta["dup_group"] = pd.Series(hashes).factorize()[0]
    print("pixel-identical duplicates:", int(len(meta) - meta["dup_group"].nunique()))

    # 1) OASIS matching
    meta["oasis_subject"], meta["match_r"], meta["match_z"] = "", np.nan, np.nan
    if a.match_index:
        mi = np.load(a.match_index)
        S = mi["stack"].astype(np.float32).reshape(len(mi["stack"]), -1)
        S = S - S.mean(1, keepdims=True)
        S /= np.linalg.norm(S, axis=1, keepdims=True) + 1e-8
        best_r = np.full(len(T), -1.0, np.float32)
        best_j = np.zeros(len(T), int)
        best_o = np.zeros(len(T), int)
        for o in range(4):  # unknown orientation convention of the Kaggle export
            To = np.stack([dihedral4(t)[o] for t in T]).astype(np.float32)
            for s in range(0, len(S), 20000):
                R = To @ S[s:s + 20000].T
                j = R.argmax(1)
                r = R[np.arange(len(T)), j]
                upd = r > best_r
                best_r[upd], best_j[upd], best_o[upd] = r[upd], j[upd] + s, o
        meta["match_orientation"] = best_o
        meta["match_r"] = best_r
        meta["match_z"] = mi["z"][best_j]
        meta["oasis_subject"] = np.where(best_r >= a.match_thr, mi["subject"][best_j], "")
        ok = meta["oasis_subject"] != ""
        print(f"matched {ok.mean():.1%} of images at r >= {a.match_thr}; "
              f"distinct subjects: {meta.loc[ok, 'oasis_subject'].nunique()}; median r {np.median(best_r):.3f}")

    # 2) pseudo-subjects
    meta["pseudo_group"] = -1
    Z = PCA(50, random_state=0).fit_transform(T)
    gid = 0
    for c, idx in meta.groupby("label4").groups.items():
        idx = np.asarray(idx)
        k = max(1, round(len(idx) / a.slices_per_subject))
        lab = AgglomerativeClustering(n_clusters=k, linkage="average").fit_predict(Z[idx]) if k > 1 else np.zeros(len(idx), int)
        meta.loc[idx, "pseudo_group"] = lab + gid
        gid += k
    meta["subject"] = np.where(meta["oasis_subject"] != "", meta["oasis_subject"], "PG" + meta["pseudo_group"].astype(str))
    np.savez_compressed(out / "kaggle4_slices.npz", X=np.stack(X), label4=meta["label4"].values,
                        subject=meta["subject"].values, files=meta["file"].values)
    meta.to_csv(out / "kaggle4_meta.csv", index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
