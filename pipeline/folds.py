"""Fold definitions, written once to CSV and reused by every experiment.

Subject level (primary): 5-fold stratified CV over *subjects*, repeated 3 times (seeds 0, 1, 2).
Inside each outer training set:
  e2e role  : 85 % train / 15 % val (early stopping) for end-to-end networks (E3).
  fs role   : 60 % "s1" (backbone fine-tuning, of which 15 % s1val for early stopping)
              40 % "s2" (feature selection + final classifier).  The backbone never sees s2, so the
              selector is not fitted on embeddings the network has memorised (Design Decisions Log).
Slice level (E6 leakage demonstration only): the same procedure applied to *slices*, ignoring
subject identity, so slices of one subject land in train and test.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


def _split(ids, y, frac, seed):
    try:
        return train_test_split(ids, test_size=frac, stratify=y, random_state=seed)
    except ValueError:  # a class with a single member
        return train_test_split(ids, test_size=frac, random_state=seed)


def make(units: pd.DataFrame, label_col, n_folds=5, repeats=3):
    rows = []
    ids, y = units["unit"].values, units[label_col].values
    for r in range(repeats):
        skf = StratifiedKFold(n_folds, shuffle=True, random_state=r)
        for f, (tr, te) in enumerate(skf.split(ids, y)):
            seed = 100 * r + f
            tr_ids, te_ids = ids[tr], ids[te]
            ytr = y[tr]
            e2e_tr, e2e_va = _split(tr_ids, ytr, 0.15, seed)
            s1, s2 = _split(tr_ids, ytr, 0.40, seed + 1)
            y_s1 = units.set_index("unit").loc[s1, label_col].values
            s1tr, s1va = _split(s1, y_s1, 0.15, seed + 2)
            role_e2e = {**{u: "train" for u in e2e_tr}, **{u: "val" for u in e2e_va}, **{u: "test" for u in te_ids}}
            role_fs = {**{u: "s1train" for u in s1tr}, **{u: "s1val" for u in s1va}, **{u: "s2" for u in s2},
                       **{u: "test" for u in te_ids}}
            for u in ids:
                rows.append(dict(unit=u, repeat=r, fold=f, role_e2e=role_e2e[u], role_fs=role_fs[u]))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="slices npz (needs 'subject')")
    ap.add_argument("--labels", required=True, help="csv with subject + label column(s)")
    ap.add_argument("--label-col", default="label4")
    ap.add_argument("--level", choices=["subject", "slice"], default="subject")
    ap.add_argument("--subject-col", default="subject")
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    d = np.load(a.data, allow_pickle=True)
    lab = pd.read_csv(a.labels)
    if "label4" in d.files and a.label_col == "label4" and a.subject_col not in lab:
        lab = pd.DataFrame({"subject": d["subject"], "label4": d["label4"]})
    lab = lab.rename(columns={a.subject_col: "subject"})
    slices = pd.DataFrame({"subject": d["subject"]})
    slices = slices.merge(lab[["subject", a.label_col]].drop_duplicates("subject"), on="subject", how="left")
    if a.level == "subject":
        units = slices.drop_duplicates("subject").rename(columns={"subject": "unit"})
    else:
        units = slices.reset_index().rename(columns={"index": "unit"})[["unit", a.label_col]]
    folds = make(units, a.label_col, repeats=a.repeats)
    folds["level"] = a.level
    folds.to_csv(a.out, index=False)
    print(folds.groupby(["repeat", "fold", "role_fs"]).size().unstack().head(5))


if __name__ == "__main__":
    main()
