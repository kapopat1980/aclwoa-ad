"""C6: feature-selection fitness, evaluated by a GPU/CPU k-NN under *grouped* inner cross-validation.

fitness(S) = alpha * (1 - BA_inner(S)) + (1 - alpha) * |S| / |F|          (Eq. 21)

Inner folds are grouped by subject (StratifiedGroupKFold), so the wrapper never sees
slices of the same subject on both sides of an inner split.  Standardisation is fitted
on each inner-training part only.
"""
from __future__ import annotations

import hashlib
import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold


def _balanced_acc(y, yp, n_classes):
    rec = []
    for c in range(n_classes):
        m = y == c
        if m.any():
            rec.append((yp[m] == c).float().mean())
    return torch.stack(rec).mean().item()


class KNNFitness:
    def __init__(self, X, y, groups, alpha=0.99, k=5, inner_folds=3, seed=0, device=None, cache=True):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.alpha, self.k = alpha, k
        self.n_features = X.shape[1]
        self.n_classes = int(np.max(y)) + 1
        y = np.asarray(y)
        splitter = StratifiedGroupKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
        self.splits = []
        for tr, va in splitter.split(X, y, groups):
            mu = X[tr].mean(0)
            sd = X[tr].std(0) + 1e-8
            A = torch.tensor((X[va] - mu) / sd, dtype=torch.float32, device=self.device)
            B = torch.tensor((X[tr] - mu) / sd, dtype=torch.float32, device=self.device)
            self.splits.append((A, B, torch.tensor(y[va], device=self.device), torch.tensor(y[tr], device=self.device)))
        self.cache = {} if cache else None
        self.n_calls = 0

    @torch.no_grad()
    def balanced_accuracy(self, mask):
        m = torch.tensor(np.asarray(mask, bool), device=self.device)
        bas = []
        for A, B, ya, yb in self.splits:
            Am, Bm = A[:, m], B[:, m]
            d = (Am * Am).sum(1, keepdim=True) + (Bm * Bm).sum(1)[None, :] - 2.0 * Am @ Bm.T
            idx = torch.topk(d, self.k, dim=1, largest=False).indices
            votes = torch.zeros(Am.shape[0], self.n_classes, device=self.device)
            nb = yb[idx]
            # distance-rank weights break ties in favour of the nearest neighbours
            wts = torch.linspace(1.0, 0.9, self.k, device=self.device).expand_as(nb)
            votes.scatter_add_(1, nb, wts)
            yp = votes.argmax(1)
            bas.append(_balanced_acc(ya, yp, self.n_classes))
        return float(np.mean(bas))

    def __call__(self, B):
        """B: (n, F) boolean masks -> fitness array (n,)"""
        B = np.atleast_2d(B).astype(bool)
        out = np.empty(B.shape[0])
        for i, b in enumerate(B):
            self.n_calls += 1
            key = None
            if self.cache is not None:
                key = hashlib.blake2b(np.packbits(b).tobytes(), digest_size=16).digest()
                if key in self.cache:
                    out[i] = self.cache[key]
                    continue
            if b.sum() == 0:
                f = 1.0
            else:
                ba = self.balanced_accuracy(b)
                f = self.alpha * (1 - ba) + (1 - self.alpha) * b.sum() / self.n_features
            out[i] = f
            if key is not None:
                self.cache[key] = f
        return out
