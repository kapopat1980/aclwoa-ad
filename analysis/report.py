"""Build every table, figure and the numbers.json file used by the manuscript, from raw result files.

  python -m analysis.report --results results --figures figures --tables tables

Any experiment whose results are missing is skipped with a message, so the script can be run at any
stage.  numbers.json collects every number quoted in the manuscript (quality gate: the text is checked
against this file).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import stats as S  # noqa: E402
from analysis.metrics import aggregate, compute  # noqa: E402

# reference light palette (dataviz skill); identity is never colour-alone (labels/legends present)
BLUE, ORANGE, AQUA, GRAY, DARK = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
                     "axes.axisbelow": True, "savefig.dpi": 300, "font.family": "DejaVu Sans"})
CLASS_NAMES = ["Non-demented", "Very mild", "Mild", "Moderate"]
CLASS_NAMES3 = ["Non-demented", "Very mild", "Mild or moderate"]
NUM = {}
DL_NAMES = {"resnet50": "ResNet-50", "densenet121": "DenseNet-121", "efficientnet_b0": "EfficientNet-B0",
            "vit_b16": "ViT-B/16", "convnext_tiny": "ConvNeXt-T", "resnet101": "ResNet-101",
            "cnn3d": "3D ResNet-18"}
METRICS = ["subj_acc", "subj_bacc", "subj_macro_f1", "subj_kappa", "subj_mcc", "subj_macro_auc"]


def col(m):
    return BLUE if str(m).startswith("ACL-WOA") else GRAY


def save(fig, figdir, name):
    fig.savefig(Path(figdir) / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(Path(figdir) / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fmt(m, s, d=3):
    return f"{m:.{d}f} ± {s:.{d}f}"


def read_shards(folder, pattern="runs_shard*.csv"):
    ps = sorted(Path(folder).glob(pattern))
    return pd.concat([pd.read_csv(p) for p in ps], ignore_index=True) if ps else None


# ============================================================================ CD diagram
def cd_diagram(ranks, cd, title, path_stem, figdir):
    ranks = ranks.sort_values()
    k = len(ranks)
    fig, ax = plt.subplots(figsize=(7.2, 0.35 * k / 2 + 1.4))
    lo, hi = 1, k
    ax.set_xlim(lo - 0.5, hi + 0.5)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.hlines(0.85, lo, hi, color=DARK, lw=0.8)
    for t in range(lo, hi + 1):
        ax.vlines(t, 0.85, 0.88, color=DARK, lw=0.8)
        ax.text(t, 0.9, str(t), ha="center", fontsize=7)
    ax.hlines(0.97, lo, lo + cd, color=DARK, lw=1.5)
    ax.text(lo + cd / 2, 0.99, f"CD = {cd:.2f}", ha="center", fontsize=7)
    names, vals = list(ranks.index), list(ranks.values)
    half = (k + 1) // 2
    for i, (n, v) in enumerate(zip(names, vals)):
        left = i < half
        y = 0.75 - (i if left else k - 1 - i) * (0.65 / max(half, 1))
        x_txt = lo - 0.4 if left else hi + 0.4
        ax.plot([v, v, x_txt], [0.85, y, y], color=col(n), lw=1.2 if col(n) == BLUE else 0.7)
        ax.text(x_txt + (-0.05 if left else 0.05), y, f"{n} ({v:.2f})", ha="right" if left else "left", va="center",
                fontsize=7, color=DARK, fontweight="bold" if col(n) == BLUE else "normal")
    # cliques: maximal groups whose rank range < CD
    cl, ycl = [], 0.8
    for i in range(k):
        j = max([jj for jj in range(i, k) if vals[jj] - vals[i] < cd])
        if j > i and not any(a <= i and j <= b for a, b in cl):
            cl.append((i, j))
    for a, b in cl:
        ax.hlines(ycl, vals[a] - 0.03, vals[b] + 0.03, color=DARK, lw=1.6)
        ycl -= 0.025
    ax.set_title(title, fontsize=8)
    save(fig, figdir, path_stem)


# ============================================================================ E1 CEC
def report_cec(res, figdir, tabdir):
    root = Path(res) / "cec"
    if not root.exists():
        print("[E1] no CEC results")
        return
    allruns = []
    for d in sorted(root.glob("cec20*_D*")):
        r = read_shards(d)
        if r is not None:
            allruns.append(r)
    if not allruns:
        return
    runs = pd.concat(allruns)
    runs.to_csv(Path(tabdir) / "E1_cec_all_runs.csv", index=False)
    summ = runs.groupby(["suite", "dim", "func", "algo"]).error.agg(["mean", "std", "median"]).reset_index()
    summ.to_csv(Path(tabdir) / "E1_cec_mean_sd.csv", index=False)
    wtl = S.cec_wtl(runs)
    wtl.to_csv(Path(tabdir) / "E1_cec_wtl_detail.csv", index=False)
    wt = wtl.groupby(["suite", "dim", "algo"]).sign.value_counts().unstack(fill_value=0).reindex(columns=["+", "=", "-"], fill_value=0)
    wt.to_csv(Path(tabdir) / "E1_cec_wtl.csv")
    rows = []
    for (s, dmn), g in summ.groupby(["suite", "dim"]):
        wide = g.pivot(index="func", columns="algo", values="mean")
        fr = S.friedman_nemenyi(wide, higher_is_better=False)
        cd_diagram(fr["ranks"], fr["cd"], f"{s.upper()} D={dmn}: Friedman p = {fr['p']:.2g}, N = {fr['N']} functions",
                   f"fig_cd_{s}_D{dmn}", figdir)
        wx = S.wilcoxon_vs_ref(wide, "ACL-WOA", higher_is_better=False)
        wx.insert(0, "suite", s); wx.insert(1, "dim", dmn)
        rows.append(wx)
        key = f"{s}_D{dmn}"
        NUM[f"E1_{key}_friedman_p"] = fr["p"]
        NUM[f"E1_{key}_cd"] = fr["cd"]
        NUM[f"E1_{key}_ranks"] = fr["ranks"].round(3).to_dict()
        NUM[f"E1_{key}_wtl"] = {a: wt.loc[(s, dmn, a)].to_dict() for a in wt.loc[(s, dmn)].index}
    wx = pd.concat(rows)
    wx.to_csv(Path(tabdir) / "E1_cec_wilcoxon_holm.csv", index=False)
    NUM["E1_wilcoxon"] = wx[["suite", "dim", "baseline", "p_holm", "verdict"]].to_dict("records")
    # convergence curves and box plots for representative functions
    for (s, dmn), g in runs.groupby(["suite", "dim"]):
        cdir = root / f"{s}_D{dmn}" / "curves"
        funcs = [f for f in (["F1", "F5", "F10", "F15", "F22", "F30"] if s == "cec2017" else ["F1", "F4", "F6", "F9", "F10", "F12"])
                 if f in set(g.func)]
        fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.2))
        for ax, f in zip(axes.ravel(), funcs):
            for al in sorted(g.algo.unique(), key=lambda a: (a == "ACL-WOA", a == "WOA")):
                cs = [np.load(p) for p in cdir.glob(f"{s}_D{dmn}_{f}_{al}_r*.npy")]
                if not cs:
                    continue
                c = np.maximum(np.nanmean(np.stack(cs), 0), 1e-8)
                x = np.linspace(0.01, 1, len(c))
                if al == "WOA":
                    ax.plot(x, c, color=ORANGE, lw=1.2, ls="--", zorder=2, label="WOA")
                else:
                    ax.plot(x, c, color=col(al), lw=1.6 if al == "ACL-WOA" else 0.6, zorder=3 if al == "ACL-WOA" else 1,
                            label="ACL-WOA" if al == "ACL-WOA" else None)
            ax.set_yscale("log"); ax.set_title(f"{f}"); ax.set_xlabel("FE / MaxFE"); ax.set_ylabel("mean error")
        for ax in axes.ravel()[len(funcs):]:
            ax.set_visible(False)
        axes.ravel()[0].plot([], [], color=GRAY, lw=0.6, label=f"{g.algo.nunique() - 2} other baselines")
        axes.ravel()[0].legend(frameon=False)
        fig.tight_layout(); save(fig, figdir, f"fig_convergence_{s}_D{dmn}")
        fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.6))
        order = ["ACL-WOA"] + sorted(a for a in g.algo.unique() if a != "ACL-WOA")
        for ax, f in zip(axes, funcs[:4]):
            data = [g[(g.func == f) & (g.algo == a)].error.values for a in order]
            bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False, medianprops=dict(color=DARK, lw=1))
            for patch, a in zip(bp["boxes"], order):
                patch.set_facecolor(col(a)); patch.set_alpha(0.8)
            ax.set_xticks(range(1, len(order) + 1), order, rotation=90); ax.set_yscale("log"); ax.set_title(f)
        fig.tight_layout(); save(fig, figdir, f"fig_box_{s}_D{dmn}")
    # continuous ablation
    for d in sorted(root.glob("ablation_*")):
        r = read_shards(d)
        if r is None:
            continue
        t = r.groupby(["func", "algo"]).error.mean().unstack()
        fr = S.friedman_nemenyi(t, higher_is_better=False)
        wx = S.wilcoxon_vs_ref(t, "ACL-WOA[ACL-WOA]", higher_is_better=False)
        wx.to_csv(Path(tabdir) / f"E4_{d.name}_wilcoxon.csv", index=False)
        pd.DataFrame({"mean_rank": fr["ranks"]}).to_csv(Path(tabdir) / f"E4_{d.name}_ranks.csv")
        NUM[f"E4_{d.name}_ranks"] = fr["ranks"].round(3).to_dict()
        NUM[f"E4_{d.name}_wilcoxon"] = wx[["baseline", "p_holm", "verdict"]].to_dict("records")


# ============================================================================ E3 / E6 deep-learning results
def dl_fold_metrics(folder, n_classes):
    rows = []
    for p in sorted(Path(folder).glob("r*f*_test_pred.csv")):
        d = pd.read_csv(p)
        tag = p.name.split("_")[0]
        P = d[[f"p{c}" for c in range(n_classes)]].values
        Ps, ys, _ = aggregate(P, d["y"].values, d["subject"].values)
        ms, _ = compute(ys, Ps, n_classes)
        ml, _ = compute(d["y"].values, P, n_classes)
        info = json.load(open(p.with_name(f"{tag}_done.json")))
        rows.append(dict(repeat=info["repeat"], fold=info["fold"], train_time_s=info["train_time_s"],
                         infer_time_s=info["test_infer_time_s"], params=info["params"],
                         **{f"subj_{k}": v for k, v in ms.items()}, **{f"slice_{k}": v for k, v in ml.items()}))
    return pd.DataFrame(rows)


def report_dl(res, dataset, tabdir, n_classes):
    root = Path(res) / "dl" / dataset
    out = {}
    if not root.exists():
        print(f"[E3] no DL results for {dataset}")
        return out
    for bb, name in DL_NAMES.items():
        f = root / f"{bb}_e2e_subject"
        if f.exists() and any(f.glob("*_test_pred.csv")):
            out[name] = dl_fold_metrics(f, n_classes).assign(method=name)
    if out:
        df = pd.concat(out.values())
        t = S.summarize(df, ["method"], METRICS + ["train_time_s", "params"])
        t.to_csv(Path(tabdir) / f"E3_{dataset}_dl_baselines.csv", index=False)
        for _, r in t.iterrows():
            NUM[f"E3_{dataset}_{r['method']}_subj_bacc"] = [r["subj_bacc_mean"], r["subj_bacc_sd"]]
    return out


def report_leakage(res, figdir, tabdir, n_classes):
    rows = []
    for ds in ["oasis", "kaggle4"]:
        for lvl in ["subject", "slice"]:
            f = Path(res) / "dl" / ds / f"resnet50_e2e_{lvl}"
            if f.exists() and any(f.glob("*_test_pred.csv")):
                m = dl_fold_metrics(f, n_classes)
                for metric in ["slice_acc", "slice_bacc", "subj_bacc"]:
                    if lvl == "slice" and metric == "subj_bacc":
                        continue
                    rows.append(dict(dataset=ds, split=f"{lvl}-level", metric=metric, mean=m[metric].mean(),
                                     sd=m[metric].std(ddof=1), n_folds=len(m)))
    if not rows:
        print("[E6] no leakage results")
        return
    t = pd.DataFrame(rows)
    t.to_csv(Path(tabdir) / "E6_leakage.csv", index=False)
    NUM["E6"] = t.to_dict("records")
    sub = t[t.metric == "slice_acc"]
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    dss = list(dict.fromkeys(sub.dataset))
    for k, (lvl, c) in enumerate([("subject-level", BLUE), ("slice-level", ORANGE)]):
        g = sub[sub.split == lvl].set_index("dataset").reindex(dss)
        x = np.arange(len(dss)) + (k - 0.5) * 0.36
        ax.bar(x, g["mean"], 0.34, yerr=g["sd"], color=c, label=f"{lvl} split", capsize=2,
               edgecolor="white", linewidth=1)
        for xi, v, sd in zip(x, g["mean"], g["sd"]):
            if np.isfinite(v):
                ax.text(xi, v + sd + 0.025, f"{v:.3f}", ha="center", fontsize=6)
    ax.set_xticks(range(len(dss)), [{"oasis": "OASIS-1", "kaggle4": "Kaggle 4-class"}[d] for d in dss])
    ax.set_ylabel("slice-level test accuracy (ResNet-50)"); ax.set_ylim(0, 1.15); ax.legend(frameon=False, loc="upper left", fontsize=6)
    save(fig, figdir, "fig_leakage")


# ============================================================================ E2 / E4 / E5 feature selection
def choose_classifier(e2):
    g = e2[e2.method == "ACL-WOA"].groupby("classifier").inner_cv_bacc.mean()
    NUM["E2_inner_cv_bacc_by_classifier"] = g.round(4).to_dict()
    return g.idxmax()


def fold_wide(df, metric, label_col="label"):
    return df.groupby([label_col, "repeat", "fold"])[metric].mean().unstack(label_col)


def report_fs(res, dataset, figdir, tabdir, dl, n_classes):
    root = Path(res) / "fs" / dataset
    e2 = read_shards(root / "e2") if (root / "e2").exists() else None
    if e2 is None:
        print("[E2] no FS results")
        return None
    clf = choose_classifier(e2)
    NUM["E2_chosen_classifier"] = clf
    e2["label"] = e2["method"]
    t_all = S.summarize(e2, ["method", "classifier"], METRICS + ["n_selected", "fs_time_s", "inner_fitness"])
    t_all.to_csv(Path(tabdir) / f"E2_{dataset}_all_classifiers.csv", index=False)
    e = e2[e2.classifier == clf].copy()
    t = S.summarize(e, ["method"], METRICS + ["n_selected", "fs_time_s", "inner_fitness"])
    t.sort_values("subj_bacc_mean", ascending=False).to_csv(Path(tabdir) / f"E2_{dataset}_{clf}.csv", index=False)
    for _, r in t.iterrows():
        NUM[f"E2_{dataset}_{r['method']}"] = {k: r[f"{k}_mean"] for k in METRICS + ["n_selected", "fs_time_s"]}
    # add end-to-end networks as competitors (same outer folds)
    comp = e[["method", "repeat", "fold", "subj_bacc", "subj_macro_f1"]].rename(columns={"method": "label"})
    for name, d in dl.items():
        comp = pd.concat([comp, d[["repeat", "fold", "subj_bacc", "subj_macro_f1"]].assign(label=f"{name} (end-to-end)")])
    wide = fold_wide(comp, "subj_bacc")
    wx = S.wilcoxon_vs_ref(wide, "ACL-WOA")
    wx.to_csv(Path(tabdir) / f"E2_{dataset}_wilcoxon_holm.csv", index=False)
    NUM["E2_wilcoxon"] = wx[["baseline", "median_diff", "p_holm", "verdict"]].to_dict("records")
    fr = S.friedman_nemenyi(wide.dropna(axis=1))
    NUM["E2_friedman"] = dict(p=fr["p"], cd=fr["cd"], N=fr["N"], k=fr["k"], ranks=fr["ranks"].round(3).to_dict())
    cd_diagram(fr["ranks"], fr["cd"], f"Subject-level balanced accuracy ({clf}): Friedman p = {fr['p']:.2g}, N = {fr['N']} folds",
               f"fig_cd_fs_{dataset}", figdir)
    # box plot
    order = wide.mean().sort_values(ascending=False).index.tolist()
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    bp = ax.boxplot([wide[m].dropna() for m in order], patch_artist=True, widths=0.6, showfliers=True,
                    flierprops=dict(markersize=3), medianprops=dict(color=DARK, lw=1))
    for patch, m in zip(bp["boxes"], order):
        patch.set_facecolor(col(m) if "end-to-end" not in m else AQUA)
    ax.set_xticks(range(1, len(order) + 1), order, rotation=60, ha="right")
    ax.set_ylabel("subject-level balanced accuracy")
    ax.text(0.99, 0.02, "blue: proposed  ·  aqua: end-to-end CNN/ViT  ·  grey: other selectors", transform=ax.transAxes,
            ha="right", fontsize=6, color="#666666")
    save(fig, figdir, f"fig_box_fs_{dataset}")
    # trade-off
    fig, ax = plt.subplots(figsize=(3.5, 2.8))
    clus = t[(t["n_selected_mean"] > 2000) & (t["n_selected_mean"] < 4000)].sort_values("subj_bacc_mean", ascending=False)
    ytop = clus["subj_bacc_mean"].max() if len(clus) else 0
    lab_y = {m: ytop - k * 0.0027 for k, m in enumerate(clus["method"])}
    for _, r in t.iterrows():
        x, y, m = r["n_selected_mean"], r["subj_bacc_mean"], r["method"]
        ax.scatter(x, y, s=28, color=col(m), edgecolor="white", lw=1, zorder=3)
        if m in lab_y:
            ax.annotate(m, (x, y), xytext=(x * 1.45, lab_y[m]), textcoords="data", fontsize=5.5, va="center",
                        arrowprops=dict(arrowstyle="-", color="#999999", lw=0.4))
        elif m == "mRMR":
            ax.annotate(m, (x, y), fontsize=5.5, xytext=(2, -8), textcoords="offset points")
        elif m == "ACL-WOA":
            ax.annotate(m, (x, y), fontsize=5.5, xytext=(-4, 3), textcoords="offset points", ha="right")
        else:
            ax.annotate(m, (x, y), fontsize=5.5, xytext=(3, 2), textcoords="offset points")
    ax.set_xscale("log"); ax.set_xlabel("selected features (mean, log scale)"); ax.set_ylabel("subject-level balanced accuracy")
    save(fig, figdir, f"fig_tradeoff_{dataset}")
    # FS convergence curves
    cdir = root / "e2" / "curves"
    if cdir.exists():
        fig, ax = plt.subplots(figsize=(3.5, 2.6))
        for m in sorted(e.method.unique(), key=lambda a: a != "ACL-WOA"):
            cs = [np.load(p) for p in cdir.glob(f"*__{m}____s2__*.npy")]
            if cs:
                c = np.nanmean(np.stack(cs), 0)
                ax.plot(np.linspace(0.01, 1, len(c)), c, color=col(m), lw=1.6 if m == "ACL-WOA" else 0.6,
                        label="ACL-WOA" if m == "ACL-WOA" else None, zorder=3 if m == "ACL-WOA" else 1)
        ax.plot([], [], color=GRAY, lw=0.6, label="other metaheuristics")
        ax.set_xlabel("FE / MaxFE"); ax.set_ylabel("best fitness (Eq. 21), mean of 30 runs"); ax.legend(frameon=False)
        save(fig, figdir, f"fig_fs_convergence_{dataset}")
    # confusion matrix + ROC (pooled over the 15 test folds, seed 0)
    probs = read_shards(root / "e2", "subject_probs_shard*.csv")
    if probs is not None:
        pk = probs[(probs.classifier == clf) & probs.job.str.contains(r"\|ACL-WOA\|\|s2\|r\d+f\ds0$", regex=True)]
        P = pk[[f"p{c}" for c in range(n_classes)]].values
        y = pk["y"].values.astype(int)
        _, cm = compute(y, P, n_classes)
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        axes[0].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(n_classes):
            for j in range(n_classes):
                axes[0].text(j, i, f"{cm[i, j]}\n({cmn[i, j]:.2f})", ha="center", va="center", fontsize=6,
                             color="white" if cmn[i, j] > 0.6 else DARK)
        axes[0].set_xticks(range(n_classes), (CLASS_NAMES3 if n_classes == 3 else CLASS_NAMES)[:n_classes], rotation=30)
        axes[0].set_yticks(range(n_classes), (CLASS_NAMES3 if n_classes == 3 else CLASS_NAMES)[:n_classes]); axes[0].grid(False)
        axes[0].set_xlabel("predicted"); axes[0].set_ylabel("true")
        axes[0].set_title("(a) Confusion matrix, pooled test subjects")
        from sklearn.metrics import roc_curve
        for c, cc in zip(range(n_classes), [BLUE, ORANGE, AQUA, "#6a4ce2"]):
            if (y == c).any() and (y != c).any():
                fpr, tpr, _ = roc_curve((y == c).astype(int), P[:, c])
                from sklearn.metrics import auc
                axes[1].plot(fpr, tpr, color=cc, lw=1.4, label=f"{(CLASS_NAMES3 if n_classes == 3 else CLASS_NAMES)[c]} vs rest (AUC {auc(fpr, tpr):.2f}, n={int((y == c).sum())})")
        axes[1].plot([0, 1], [0, 1], color=GRAY, lw=0.6, ls="--")
        axes[1].set_xlabel("false-positive rate"); axes[1].set_ylabel("true-positive rate"); axes[1].legend(frameon=False, fontsize=6)
        axes[1].set_title("(b) One-vs-rest ROC, pooled")
        fig.tight_layout(); save(fig, figdir, f"fig_confusion_roc_{dataset}")
        NUM["E2_pooled_confusion"] = cm.tolist()
    # featsets
    fsd = read_shards(root / "featsets") if (root / "featsets").exists() else None
    if fsd is not None:
        fsd = fsd[fsd.classifier == clf]
        fused = e[e.method.isin(["ACL-WOA", "All features"])].assign()
        tt = S.summarize(pd.concat([fsd, fused]), ["feature_set", "method"], METRICS + ["n_selected"])
        tt.to_csv(Path(tabdir) / f"E2b_{dataset}_feature_sets.csv", index=False)
        NUM["E2b_featsets"] = tt[["feature_set", "method", "subj_bacc_mean", "subj_bacc_sd", "n_selected_mean"]].to_dict("records")
    # E4 ablation
    ab = read_shards(root / "e4") if (root / "e4").exists() else None
    if ab is not None:
        tt = S.summarize(ab, ["variant"], METRICS + ["n_selected", "inner_fitness"])
        tt.to_csv(Path(tabdir) / f"E4_{dataset}_ablation.csv", index=False)
        ab["label"] = ab["variant"]
        wa = ab.groupby(["label", "repeat", "fold", "seed_idx"]).inner_fitness.mean().unstack("label")
        wxa = S.wilcoxon_vs_ref(wa, "ACL-WOA", higher_is_better=False)
        wb = ab.groupby(["label", "repeat", "fold"]).subj_bacc.mean().unstack("label")
        wxb = S.wilcoxon_vs_ref(wb, "ACL-WOA")
        wxa.assign(metric="inner_fitness (30 paired runs)").pipe(lambda d: pd.concat([d, wxb.assign(metric="subj_bacc (15 folds)")])) \
            .to_csv(Path(tabdir) / f"E4_{dataset}_ablation_wilcoxon.csv", index=False)
        NUM["E4_ablation"] = tt[["variant", "inner_fitness_mean", "subj_bacc_mean", "n_selected_mean"]].to_dict("records")
        NUM["E4_ablation_wilcoxon_fitness"] = wxa[["baseline", "p_holm", "verdict"]].to_dict("records")
        order = tt.sort_values("inner_fitness_mean")["variant"].tolist()
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
        for ax, met, lab in [(axes[0], "inner_fitness", "inner fitness (lower is better)"),
                             (axes[1], "subj_bacc", "test subject-level balanced accuracy")]:
            g = tt.set_index("variant").loc[order]
            ax.barh(range(len(order)), g[f"{met}_mean"], xerr=g[f"{met}_sd"], color=[col("ACL-WOA" if v == "ACL-WOA" else "x") for v in order],
                    capsize=2, height=0.7, edgecolor="white")
            ax.set_xlabel(lab)
        axes[0].set_yticks(range(len(order)), order); axes[0].invert_yaxis()
        fig.tight_layout(); save(fig, figdir, f"fig_ablation_{dataset}")
    # E5 sensitivity
    se = read_shards(root / "e5") if (root / "e5").exists() else None
    if se is not None:
        se["param"] = se.variant.str.split("=").str[0]
        se["value"] = se.variant.str.split("=").str[1].astype(float)
        tt = S.summarize(se, ["param", "value"], ["subj_bacc", "n_selected", "inner_fitness"])
        tt.to_csv(Path(tabdir) / f"E5_{dataset}_sensitivity.csv", index=False)
        NUM["E5"] = tt[["param", "value", "subj_bacc_mean", "subj_bacc_sd", "n_selected_mean"]].to_dict("records")
        fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.2), sharey=True)
        for ax, (p, g) in zip(axes, tt.groupby("param")):
            ax.errorbar(g["value"], g["subj_bacc_mean"], yerr=g["subj_bacc_sd"], color=BLUE, marker="o", ms=4, lw=1.2, capsize=2)
            ax.set_xlabel({"alpha": "α", "pop": "population size", "beta": "Lévy β", "k_stag": "stagnation k"}.get(p, p))
            if p == "alpha":
                ax.set_xscale("logit")
        axes[0].set_ylabel("subject-level BA")
        fig.tight_layout(); save(fig, figdir, f"fig_sensitivity_{dataset}")
    rl = read_shards(root / "replearn") if (root / "replearn").exists() else None
    if rl is not None:
        rl = rl[rl.classifier == clf]
        tt = S.summarize(rl, ["variant"], ["inner_knn_bacc", "subj_bacc", "n_selected"])
        tt.to_csv(Path(tabdir) / f"E2c_{dataset}_representation_leakage.csv", index=False)
        NUM["E2c_replearn"] = tt[["variant", "inner_knn_bacc_mean", "subj_bacc_mean", "n_selected_mean"]].to_dict("records")
    return clf


def report_xai(res, dataset, tabdir):
    p = Path(res) / "xai" / dataset / "xai_enrichment.csv"
    if not p.exists():
        print("[E7] no XAI results")
        return
    d = pd.read_csv(p)
    # slices of one subject are not independent: average per subject first, then test across subjects
    cols = [c for c in d.columns if c.split("_")[0] in ("gradcam", "selected", "null")]
    ds = d.groupby("subject")[cols].mean()
    from scipy.stats import wilcoxon
    names = {"gradcam": "Grad-CAM", "selected": "selected-feature map", "null": "random-channel map (same size)"}
    rows = []
    for t in ["CSF", "GM", "WM"]:
        for m in ["gradcam", "selected", "null"]:
            v = ds[f"{m}_{t}"].dropna()
            lo, hi = S.ci95(v)
            rows.append(dict(tissue=t, map=names[m], mean_enrichment=v.mean(), ci_lo=lo, ci_hi=hi, n_subjects=len(v), p_vs_random=np.nan))
        dd = (ds[f"selected_{t}"] - ds[f"null_{t}"]).dropna()
        rows.append(dict(tissue=t, map="selected minus random", mean_enrichment=dd.mean(), ci_lo=S.ci95(dd)[0], ci_hi=S.ci95(dd)[1],
                         n_subjects=len(dd), p_vs_random=wilcoxon(dd).pvalue if (dd != 0).any() else 1.0))
    t = pd.DataFrame(rows)
    t.to_csv(Path(tabdir) / f"E7_{dataset}_enrichment.csv", index=False)
    NUM["E7"] = t.to_dict("records")
    NUM["E7_n_slices"] = len(d)


def report_full(res, dataset, tabdir, figdir, dl, clf):
    root = Path(res) / "fs_full" / dataset / "full"
    if not root.exists():
        return
    f = read_shards(root)
    f = f[f.classifier == clf].copy()
    f["label"] = np.where(f.variant.fillna("") != "", f.method + " (" + f.variant.fillna("") + ")", f.method)
    t = S.summarize(f, ["label"], METRICS + ["n_selected", "inner_knn_bacc"])
    t.sort_values("subj_bacc_mean", ascending=False).to_csv(Path(tabdir) / f"E2d_{dataset}_posthoc_fullfold.csv", index=False)
    comp = f[["label", "repeat", "fold", "subj_bacc"]]
    for name, d in dl.items():
        comp = pd.concat([comp, d[["repeat", "fold", "subj_bacc"]].assign(label=f"{name} (end-to-end)")])
    wide = fold_wide(comp, "subj_bacc")
    wx = S.wilcoxon_vs_ref(wide, "ACL-WOA")
    wx.to_csv(Path(tabdir) / f"E2d_{dataset}_posthoc_wilcoxon.csv", index=False)
    NUM["E2d_posthoc"] = t[["label", "subj_bacc_mean", "subj_bacc_sd", "n_selected_mean", "inner_knn_bacc_mean"]].to_dict("records")
    NUM["E2d_posthoc_wilcoxon"] = wx[["baseline", "median_diff", "p_holm", "verdict"]].to_dict("records")


def report_cohort(prep, tabdir):
    p = Path(prep) / "subjects.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    t = d.groupby("CDR").agg(n=("subject", "size"), age_mean=("Age", "mean"), age_sd=("Age", "std"),
                             female=("M/F", lambda s: int((s == "F").sum())), mmse_mean=("MMSE", "mean"),
                             mmse_sd=("MMSE", "std"), nwbv_mean=("nWBV", "mean"))
    t.to_csv(Path(tabdir) / "T_cohort.csv")
    NUM["cohort"] = t.round(3).reset_index().to_dict("records")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--prep", default="prep/oasis")
    ap.add_argument("--figures", default="figures")
    ap.add_argument("--tables", default="tables")
    ap.add_argument("--dataset", default="oasis")
    ap.add_argument("--n-classes", type=int, default=4)
    a = ap.parse_args()
    Path(a.figures).mkdir(parents=True, exist_ok=True)
    Path(a.tables).mkdir(parents=True, exist_ok=True)
    report_cohort(a.prep, a.tables)
    report_cec(a.results, a.figures, a.tables)
    dl = report_dl(a.results, a.dataset, a.tables, a.n_classes)
    clf = report_fs(a.results, a.dataset, a.figures, a.tables, dl, a.n_classes)
    if clf:
        report_full(a.results, a.dataset, a.tables, a.figures, dl, clf)
    report_leakage(a.results, a.figures, a.tables, a.n_classes)
    report_xai(a.results, a.dataset, a.tables)
    json.dump(NUM, open(Path(a.tables) / "numbers.json", "w"), indent=1, default=lambda o: float(o) if np.isscalar(o) else str(o))
    print("tables ->", a.tables, "| figures ->", a.figures, "| numbers.json keys:", len(NUM))


if __name__ == "__main__":
    main()
