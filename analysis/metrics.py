"""Classification metrics (subject- and slice-level)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score)


def aggregate(prob, y, subject, how="mean"):
    """Slice -> subject: mean probability (default) or majority vote."""
    df = pd.DataFrame(prob)
    nc = prob.shape[1]
    df["subject"], df["y"] = subject, y
    if how == "mean":
        g = df.groupby("subject").mean(numeric_only=True)
        P = g[list(range(nc))].values
    else:
        df["vote"] = prob.argmax(1)
        g = df.groupby("subject").agg(y=("y", "first"), vote=("vote", lambda v: np.bincount(v, minlength=nc).argmax()))
        P = np.eye(nc)[g["vote"].values]
    return P, g["y"].values.astype(int), g.index.values


def macro_auc(y, P):
    present = [c for c in range(P.shape[1]) if (y == c).any() and (y != c).any()]
    if not present:
        return np.nan
    return float(np.mean([roc_auc_score((y == c).astype(int), P[:, c]) for c in present]))


def compute(y, P, n_classes=None):
    n_classes = n_classes or P.shape[1]
    yp = P.argmax(1)
    labels = list(range(n_classes))
    cm = confusion_matrix(y, yp, labels=labels)
    out = dict(
        acc=accuracy_score(y, yp),
        bacc=balanced_accuracy_score(y, yp),
        macro_f1=f1_score(y, yp, average="macro", labels=[c for c in labels if (y == c).any()], zero_division=0),
        kappa=cohen_kappa_score(y, yp, labels=labels),
        mcc=matthews_corrcoef(y, yp),
        macro_auc=macro_auc(y, P),
        n=len(y),
    )
    for c in labels:
        tp, fn = cm[c, c], cm[c].sum() - cm[c, c]
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        out[f"prec_{c}"] = tp / (tp + fp) if tp + fp else np.nan
        out[f"rec_{c}"] = tp / (tp + fn) if tp + fn else np.nan
        out[f"spec_{c}"] = tn / (tn + fp) if tn + fp else np.nan
        out[f"support_{c}"] = int(tp + fn)
    return out, cm
