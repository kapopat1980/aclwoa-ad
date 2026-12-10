"""Non-metaheuristic selectors (E2): mRMR, ReliefF, LASSO, PCA, RFE.

All are fitted on the s2 partition of the outer-training fold only.  The subset size k of the
ranking methods is chosen from K_GRID by the same grouped inner k-NN balanced accuracy that the
metaheuristics optimise, so every selector is tuned by the same criterion.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

K_GRID = (16, 32, 64, 128, 256, 512)


def mrmr_rank(X, y, k_max, seed=0):
    """Greedy mRMR (MID form): relevance = MI(feature; class), redundancy = mean |Pearson r| with the
    already-selected set (a common continuous-feature approximation of the MI redundancy term)."""
    rel = mutual_info_classif(X, y, random_state=seed)
    Z = StandardScaler().fit_transform(X)
    Zn = Z / (np.linalg.norm(Z, axis=0) + 1e-12)
    sel = [int(np.argmax(rel))]
    red = np.abs(Zn.T @ Zn[:, sel[0]])
    for _ in range(1, min(k_max, X.shape[1])):
        score = rel - red / len(sel)
        score[sel] = -np.inf
        j = int(np.argmax(score))
        sel.append(j)
        red += np.abs(Zn.T @ Zn[:, j])
    return np.array(sel)


def relieff_rank(X, y, n_neighbors=10):
    from skrebate import ReliefF
    r = ReliefF(n_neighbors=n_neighbors, n_jobs=-1).fit(StandardScaler().fit_transform(X), y)
    return np.argsort(-r.feature_importances_)


def rfe_rank(X, y, seed=0, frac=0.1):
    """Recursive feature elimination with a linear SVM (Guyon et al. 2002).
    Each round removes 10 % of the *remaining* features with the smallest squared weights; features
    removed in the same round are ordered by weight, so the returned ranking has no ties (sklearn's
    RFE with a fractional step removes a fixed count per round and leaves large tied blocks)."""
    Z = StandardScaler().fit_transform(X)
    remaining = np.arange(Z.shape[1])
    eliminated = []
    while len(remaining) > 1:
        svm = LinearSVC(C=0.1, dual=False, max_iter=5000, random_state=seed).fit(Z[:, remaining], y)
        w = (svm.coef_ ** 2).sum(0)
        k = max(1, int(frac * len(remaining)))
        order = np.argsort(w)                      # weakest first
        eliminated.extend(remaining[order[:k]].tolist())
        remaining = remaining[order[k:]]
    eliminated.extend(remaining.tolist())
    return np.array(eliminated[::-1])              # strongest first


def lasso_mask(X, y, groups, seed=0, Cs=(0.001, 0.003, 0.01, 0.03, 0.1, 0.3)):
    """L1-penalised (one-vs-rest) logistic regression; C chosen by subject-grouped inner CV on
    balanced accuracy.  Written as an explicit loop because LogisticRegressionCV fails when a rare
    class (e.g. CDR 2, two subjects in the cohort) is absent from an inner training fold."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.multiclass import OneVsRestClassifier
    Z = StandardScaler().fit_transform(X)
    splits = list(StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(Z, y, groups))

    def model(C):
        return OneVsRestClassifier(LogisticRegression(penalty="l1", solver="liblinear", C=C,
                                                      class_weight="balanced", max_iter=2000, random_state=seed))

    scores = []
    for C in Cs:
        s = []
        for tr, va in splits:
            if len(np.unique(y[tr])) < 2:
                continue
            s.append(balanced_accuracy_score(y[va], model(C).fit(Z[tr], y[tr]).predict(Z[va])))
        scores.append(np.mean(s) if s else -1)
    m = model(Cs[int(np.argmax(scores))]).fit(Z, y)
    coef = np.vstack([e.coef_ for e in m.estimators_])
    mask = np.any(np.abs(coef) > 1e-8, axis=0)
    if mask.sum() == 0:
        mask[np.argmax(np.abs(coef).sum(0))] = True
    return mask


def pick_k(rank, fitness, n_features):
    best = None
    for k in K_GRID:
        if k > n_features:
            break
        m = np.zeros(n_features, bool)
        m[rank[:k]] = True
        f = fitness(m[None])[0]
        if best is None or f < best[0]:
            best = (f, m)
    return best[1]


class PCATransform:
    """PCA keeping 95 % variance (fitted on s2); 'number of features' = number of components."""

    def __init__(self, var=0.95):
        self.var = var

    def fit(self, X):
        self.sc = StandardScaler().fit(X)
        self.p = PCA(self.var, svd_solver="full").fit(self.sc.transform(X))
        return self

    def transform(self, X):
        return self.p.transform(self.sc.transform(X))
