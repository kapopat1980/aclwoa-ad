"""Feature selection + final classification on fold embeddings (E2, E4, E5 and related analyses).

For every outer fold (repeat r, fold f):
  1. load embeddings of s2 (selection data) and test from finetune.py (mode fs)
  2. run a selector on s2 only (fitness = grouped inner k-NN, Eq. 21)
  3. train final classifiers (SVM-RBF, XGBoost, MLP) on s2 with the selected features
  4. predict test slices, aggregate to subjects (mean probability), compute metrics

Experiments (--exp):
  e2        12 metaheuristics x 2 seeds per fold (= 30 runs) + mRMR/ReliefF/LASSO/PCA/RFE + all features
  featsets  ACL-WOA on each single backbone and on the fused vector, + all-features references
  e4        ablation variants of ACL-WOA (fused features)
  e5        one-at-a-time sensitivity (alpha, population, Levy beta, stagnation k), repeat 0 only
  replearn  ACL-WOA fitted on s1 embeddings (seen by the backbone) instead of s2: representation-leakage check

Resumable: finished job ids are skipped.  Outputs in <out>/<exp>/ :
  runs_shard*.csv (one row per job x classifier), masks_shard*.csv (hex-packed selected features),
  subject_probs_shard*.csv, curves/*.npy
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aclwoa.fitness import KNNFitness  # noqa: E402
from aclwoa.registry import ALGORITHMS, ablation_variants, run_binary  # noqa: E402
from analysis.metrics import aggregate, compute  # noqa: E402
from pipeline import selectors as SEL  # noqa: E402

FEATS = {"r50": "resnet50", "r101": "resnet101", "cnxt": "convnext_tiny"}


def load_fold(emb_root, level, r, f, fs, part, tag="fs"):
    Xs, meta = [], None
    for k in fs.split("+"):
        z = np.load(Path(emb_root) / f"{FEATS[k]}_{tag}_{level}" / f"r{r}f{f}_emb.npz", allow_pickle=True)
        Xs.append(z[f"{part}_X"].astype(np.float32))
        m = (z[f"{part}_y"].astype(int), z[f"{part}_subject"].astype(str), z[f"{part}_idx"])
        if meta is not None:
            assert np.array_equal(meta[2], m[2]), "embedding rows of the backbones are not aligned"
        meta = m
    return np.concatenate(Xs, 1), meta[0], meta[1]


# ----------------------------------------------------------------------------- final classifiers
def _balanced_oversample(y, rng):
    idx = []
    n = np.bincount(y).max()
    for c in np.unique(y):
        ic = np.where(y == c)[0]
        idx.append(rng.choice(ic, n, replace=True))
    return np.concatenate(idx)


def make_clf(name, n_classes, seed):
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    if name == "SVM":
        return make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", probability=True, class_weight="balanced",
                                                   random_state=seed))
    if name == "MLP":
        return make_pipeline(StandardScaler(), MLPClassifier((256,), alpha=1e-3, early_stopping=True, max_iter=300,
                                                             random_state=seed))
    if name == "XGB":
        import torch
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                             tree_method="hist", device="cuda" if torch.cuda.is_available() else "cpu",
                             objective="multi:softprob", num_class=n_classes, random_state=seed, verbosity=0)
    raise ValueError(name)


def fit_predict(name, Xtr, ytr, Xte, n_classes, seed):
    rng = np.random.default_rng(seed)
    idx = _balanced_oversample(ytr, rng) if name in ("MLP", "XGB") else np.arange(len(ytr))
    present = np.unique(ytr)
    remap = {c: i for i, c in enumerate(present)}  # a class may be absent from a small training set
    clf = make_clf(name, len(present), seed)
    clf.fit(Xtr[idx], np.vectorize(remap.get)(ytr[idx]))
    P = np.zeros((len(Xte), n_classes))
    P[:, present] = clf.predict_proba(Xte)
    return P


def inner_cv_bacc(name, X, y, groups, n_classes, seed):
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedGroupKFold
    s = []
    for tr, va in StratifiedGroupKFold(3, shuffle=True, random_state=seed).split(X, y, groups):
        P = fit_predict(name, X[tr], y[tr], X[va], n_classes, seed)
        Pa, ya, _ = aggregate(P, y[va], groups[va])
        s.append(balanced_accuracy_score(ya, Pa.argmax(1)))
    return float(np.mean(s))


# ----------------------------------------------------------------------------- job list
E5_ALL_REPEATS = False


def jobs_for(exp, n_rep, n_fold):
    J = []
    folds = [(r, f) for r in range(n_rep) for f in range(n_fold)]
    if exp == "e2":
        for r, f in folds:
            for m in ALGORITHMS:
                for s in range(2):
                    J.append(dict(fs="r50+r101+cnxt", method=m, r=r, f=f, s=s, params={}, transfer=None))
            for m in ["mRMR", "ReliefF", "LASSO", "PCA", "RFE", "All features"]:
                J.append(dict(fs="r50+r101+cnxt", method=m, r=r, f=f, s=0, params={}, transfer=None))
    elif exp == "featsets":
        for r, f in folds:
            for fs in ["r50", "r101", "cnxt"]:
                for s in range(2):
                    J.append(dict(fs=fs, method="ACL-WOA", r=r, f=f, s=s, params={}, transfer=None))
                J.append(dict(fs=fs, method="All features", r=r, f=f, s=0, params={}, transfer=None))
    elif exp == "e4":
        for r, f in folds:
            for k, (p, tr) in ablation_variants().items():
                for s in range(2):
                    J.append(dict(fs="r50+r101+cnxt", method="ACL-WOA", variant=k, r=r, f=f, s=s, params=p, transfer=tr))
    elif exp == "e5":
        grid = {"alpha": [0.9, 0.95, 0.99, 0.999], "pop": [10, 20, 30, 50], "beta": [1.2, 1.5, 1.8],
                "k_stag": [3, 5, 10, 20]}
        e5_folds = folds if E5_ALL_REPEATS else [(0, f) for f in range(n_fold)]
        for r, f in e5_folds:
            for prm, vals in grid.items():
                for v in vals:
                    for s in range(2):
                        J.append(dict(fs="r50+r101+cnxt", method="ACL-WOA", variant=f"{prm}={v}", r=r, f=f, s=s,
                                      params={prm: v}, transfer=None))
    elif exp == "full":
        # post hoc: backbones fine-tuned on the full outer-training fold (emb-tag fsfull)
        for r, f in folds:
            for m in ["ACL-WOA", "WOA", "HHO", "IWOA", "LSWOA", "CWOA"]:
                for s in range(2):
                    J.append(dict(fs="r50+r101+cnxt", method=m, r=r, f=f, s=s, params={}, transfer=None))
            for s in range(2):
                J.append(dict(fs="r50+r101+cnxt", method="ACL-WOA", variant="S-shaped transfer", r=r, f=f, s=s,
                              params={}, transfer="S"))
            for m in ["All features", "LASSO", "mRMR"]:
                J.append(dict(fs="r50+r101+cnxt", method=m, r=r, f=f, s=0, params={}, transfer=None))
    elif exp == "replearn":
        for r, f in folds:
            for part in ["s1", "s2"]:
                J.append(dict(fs="r50+r101+cnxt", method="ACL-WOA", variant=f"select+train on {part}", part=part,
                              r=r, f=f, s=0, params={}, transfer=None))
    for j in J:
        j.setdefault("variant", "")
        j.setdefault("part", "s2")
        j["id"] = f"{j['fs']}|{j['method']}|{j['variant']}|{j['part']}|r{j['r']}f{j['f']}s{j['s']}"
    return J


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True, help="results/dl/<dataset> folder with *_fs_<level> sub-folders")
    ap.add_argument("--exp", required=True, choices=["e2", "featsets", "e4", "e5", "replearn", "full"])
    ap.add_argument("--emb-tag", default="fs", help="fs (s1/s2 design) or fsfull (post-hoc full-fold backbones)")
    ap.add_argument("--level", default="subject")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-classes", type=int, default=4)
    ap.add_argument("--max-fe", type=int, default=1500)
    ap.add_argument("--pop", type=int, default=30)
    ap.add_argument("--alpha", type=float, default=0.99)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--classifiers", default=None, help="default: all three for e2/featsets/replearn, SVM otherwise")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--e5-all-repeats", action="store_true", help="run E5 on all repeats (default: repeat 0 only)")
    ap.add_argument("--variants", default=None, help="semicolon-separated subset of E4 variant names")
    ap.add_argument("--methods", default=None, help="comma-separated subset of methods to run (default: all of the experiment)")
    a = ap.parse_args()
    clfs = (a.classifiers or ("SVM,XGB,MLP" if a.exp in ("e2", "featsets", "replearn", "full") else "SVM")).split(",")
    out = Path(a.out) / a.exp
    out.mkdir(parents=True, exist_ok=True)
    runs_csv = out / f"runs_shard{a.shard}.csv"
    done = set()
    for p in out.glob("runs_shard*.csv"):
        done |= set(pd.read_csv(p)["job"].unique())
    global E5_ALL_REPEATS
    E5_ALL_REPEATS = a.e5_all_repeats
    allj = jobs_for(a.exp, a.repeats, a.n_folds)
    if a.variants:
        keepv = set(v.strip() for v in a.variants.split(";"))
        allj = [j for j in allj if j.get("variant") in keepv]
    if a.methods:
        keep = set(m.strip() for m in a.methods.split(","))
        allj = [j for j in allj if j["method"] in keep]
    J = [j for i, j in enumerate(allj) if i % a.n_shards == a.shard and j["id"] not in done]
    print(f"{a.exp}: {len(J)} jobs", flush=True)
    cache, fcache = {}, {}
    for n, j in enumerate(J):
        key = (j["fs"], j["r"], j["f"], j["part"])
        if key not in cache:
            cache.clear(); fcache.clear()
            cache[key] = (load_fold(a.emb, a.level, j["r"], j["f"], j["fs"], j["part"], a.emb_tag),
                          load_fold(a.emb, a.level, j["r"], j["f"], j["fs"], "test", a.emb_tag))
        (Xs, ys, gs), (Xt, yt, gt) = cache[key]
        alpha = j["params"].get("alpha", a.alpha)
        fkey = (key, alpha)
        if fkey not in fcache:
            fcache[fkey] = KNNFitness(Xs, ys, gs, alpha=alpha, seed=j["r"] * 10 + j["f"])
        fit = fcache[fkey]
        seed = 10000 * j["r"] + 100 * j["f"] + j["s"]
        t0 = time.time()
        curve = None
        transform = None
        m = j["method"]
        if m in ALGORITHMS:
            prm = {k: v for k, v in j["params"].items() if k not in ("alpha", "pop")}
            res = run_binary(m, fit, Xs.shape[1], a.max_fe, seed, pop=j["params"].get("pop", a.pop),
                             transfer=j["transfer"], params=prm)
            mask, curve = res["best_x"].astype(bool), res["curve"]
        elif m == "All features":
            mask = np.ones(Xs.shape[1], bool)
        elif m == "mRMR":
            mask = SEL.pick_k(SEL.mrmr_rank(Xs, ys, max(SEL.K_GRID), seed), fit, Xs.shape[1])
        elif m == "ReliefF":
            mask = SEL.pick_k(SEL.relieff_rank(Xs, ys), fit, Xs.shape[1])
        elif m == "RFE":
            mask = SEL.pick_k(SEL.rfe_rank(Xs, ys, seed), fit, Xs.shape[1])
        elif m == "LASSO":
            mask = SEL.lasso_mask(Xs, ys, gs, seed)
        elif m == "PCA":
            transform = SEL.PCATransform().fit(Xs)
            mask = None
        fs_time = time.time() - t0
        if transform is None:
            Xs_sel, Xt_sel, n_sel = Xs[:, mask], Xt[:, mask], int(mask.sum())
            inner_fit = float(fit(mask[None])[0])
            inner_ba = fit.balanced_accuracy(mask)
            mp = out / f"masks_shard{a.shard}.csv"
            pd.DataFrame([dict(job=j["id"], n_total=len(mask), hex=np.packbits(mask).tobytes().hex())]).to_csv(
                mp, mode="a", header=not mp.exists(), index=False)
        else:
            Xs_sel, Xt_sel = transform.transform(Xs), transform.transform(Xt)
            n_sel = Xs_sel.shape[1]
            inner_fit = inner_ba = np.nan
        rows, probs = [], []
        for c in clfs:
            t1 = time.time()
            icv = inner_cv_bacc(c, Xs_sel, ys, gs, a.n_classes, seed)
            P = fit_predict(c, Xs_sel, ys, Xt_sel, a.n_classes, seed)
            clf_time = time.time() - t1
            Ps, ysub, subs = aggregate(P, yt, gt)
            ms, _ = compute(ysub, Ps, a.n_classes)
            ml, _ = compute(yt, P, a.n_classes)
            row = dict(job=j["id"], exp=a.exp, feature_set=j["fs"], method=m, variant=j["variant"], part=j["part"],
                       repeat=j["r"], fold=j["f"], seed_idx=j["s"], seed=seed, classifier=c, n_selected=n_sel,
                       n_total=Xs.shape[1], inner_fitness=inner_fit, inner_knn_bacc=inner_ba, inner_cv_bacc=icv,
                       fs_time_s=fs_time, clf_time_s=clf_time, params=json.dumps(j["params"]),
                       **{f"subj_{k}": v for k, v in ms.items()}, **{f"slice_{k}": v for k, v in ml.items()})
            rows.append(row)
            probs.append(pd.DataFrame(Ps, columns=[f"p{k}" for k in range(a.n_classes)]).assign(
                job=j["id"], classifier=c, subject=subs, y=ysub))
        new = not runs_csv.exists()
        with open(runs_csv, "a", newline="") as fh:
            w = csv.DictWriter(fh, list(rows[0].keys()))
            if new:
                w.writeheader()
            w.writerows(rows)
        pp = out / f"subject_probs_shard{a.shard}.csv"
        pd.concat(probs).to_csv(pp, mode="a", header=not pp.exists(), index=False)
        if curve is not None:
            cp = out / "curves"
            cp.mkdir(exist_ok=True)
            np.save(cp / (j["id"].replace("|", "__").replace("/", "_").replace(" ", "") + ".npy"), curve)
        print(f"[{n + 1}/{len(J)}] {j['id']} nsel={n_sel} fs={fs_time:.1f}s "
              f"subjBA[{clfs[0]}]={rows[0]['subj_bacc']:.3f}", flush=True)


if __name__ == "__main__":
    main()
