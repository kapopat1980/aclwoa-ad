"""Statistical tests: summaries with 95 % CIs, Wilcoxon signed-rank with Holm correction,
Friedman test with Nemenyi critical difference, CEC win/tie/loss counts."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def ci95(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        return np.nan, np.nan
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return x.mean() - h, x.mean() + h


def corrected_ci95(x, test_train_ratio):
    """Nadeau & Bengio (2003) corrected resampled t interval for repeated k-fold CV."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 2:
        return np.nan, np.nan
    var = x.var(ddof=1) * (1.0 / n + test_train_ratio)
    h = stats.t.ppf(0.975, n - 1) * np.sqrt(var)
    return x.mean() - h, x.mean() + h


def summarize(df, by, metrics, ratio=None):
    rows = []
    for key, g in df.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(by, key))
        r["n"] = len(g)
        for m in metrics:
            v = g[m].values.astype(float)
            lo, hi = ci95(v)
            r[f"{m}_mean"], r[f"{m}_sd"], r[f"{m}_ci_lo"], r[f"{m}_ci_hi"] = np.nanmean(v), np.nanstd(v, ddof=1), lo, hi
            if ratio is not None:
                r[f"{m}_cci_lo"], r[f"{m}_cci_hi"] = corrected_ci95(v, ratio)
        rows.append(r)
    return pd.DataFrame(rows)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def wilcoxon_vs_ref(wide, ref, higher_is_better=True):
    """wide: rows = paired blocks (e.g. folds), columns = methods."""
    rows = []
    for m in wide.columns:
        if m == ref:
            continue
        d = (wide[ref] - wide[m]).dropna()
        if not higher_is_better:
            d = -d
        nz = d[np.abs(d) > 1e-12]
        if len(nz) == 0:
            W, p, rbc = np.nan, 1.0, 0.0
        else:
            res = stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided")
            W, p = res.statistic, res.pvalue
            rp = stats.rankdata(np.abs(nz))
            rbc = (rp[nz > 0].sum() - rp[nz < 0].sum()) / rp.sum()  # matched-pairs rank-biserial
        rows.append(dict(baseline=m, n_pairs=len(d), median_diff=float(np.median(d)) if len(d) else np.nan,
                         wins=int((d > 1e-12).sum()), ties=int((np.abs(d) <= 1e-12).sum()), losses=int((d < -1e-12).sum()),
                         W=W, p=p, rank_biserial=rbc))
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p"].values)
        out["verdict"] = np.where(out["p_holm"] >= 0.05, "no significant difference",
                                  np.where(out["median_diff"] > 0, "ref significantly better", "ref significantly worse"))
    return out


def friedman_nemenyi(wide, higher_is_better=True, alpha=0.05):
    W = wide.dropna()
    k, N = W.shape[1], W.shape[0]
    stat, p = stats.friedmanchisquare(*[W[c].values for c in W.columns])
    R = W.rank(axis=1, ascending=not higher_is_better).mean()
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    cd = q * np.sqrt(k * (k + 1) / (6.0 * N))
    return dict(chi2=stat, p=p, k=k, N=N, cd=cd, ranks=R.sort_values())


def cec_wtl(runs, ref="ACL-WOA", alpha=0.05):
    """Per function: Mann-Whitney U (independent runs) of ref vs each algorithm, Holm-corrected across
    algorithms; '+' ref better, '=' no significant difference, '-' ref worse."""
    rows = []
    for (s, d, f), g in runs.groupby(["suite", "dim", "func"]):
        a = g[g.algo == ref]["error"].values
        tmp = []
        for al, h in g[g.algo != ref].groupby("algo"):
            b = h["error"].values
            if np.allclose(a, a[0]) and np.allclose(b, a[0]):
                p = 1.0
            else:
                p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
            tmp.append((al, p, np.median(a), np.median(b)))
        adj = holm([t[1] for t in tmp])
        for (al, p, ma, mb), pa in zip(tmp, adj):
            sign = "=" if pa >= alpha else ("+" if ma < mb else "-")
            rows.append(dict(suite=s, dim=d, func=f, algo=al, p=p, p_holm=pa, median_ref=ma, median_alg=mb, sign=sign))
    return pd.DataFrame(rows)
