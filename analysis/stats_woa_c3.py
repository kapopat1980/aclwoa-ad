"""'WOA + C3 only' (Lévy step added to plain WOA) vs ACL-WOA and WOA on all CEC suites (30 runs, same seeds)."""
import glob, sys, json
from pathlib import Path
import pandas as pd, numpy as np
from scipy.stats import mannwhitneyu, wilcoxon, friedmanchisquare
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.stats import holm

C3, R, T = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
rows, wil, ranks = [], [], {}
for suite, dim in (("cec2017", 30), ("cec2017", 50), ("cec2022", 20)):
    c = pd.concat(pd.read_csv(f) for f in glob.glob(str(C3 / f"c3_shard*/results/cec_c3/ablation_{suite}_D{dim}/runs_shard*.csv")))
    c["algo"] = "WOA+C3"
    e = pd.concat(pd.read_csv(f) for f in glob.glob(str(R / f"cec/{suite}_D{dim}/runs_shard*.csv")))
    e = e[e.algo.isin(["ACL-WOA", "WOA"])]
    d = pd.concat([c, e])[["func", "algo", "run", "error"]]
    means = d.groupby(["func", "algo"]).error.mean().unstack()
    # per-function Mann-Whitney, Holm over the two pairs per function
    for f, g in d.groupby("func"):
        pairs = [("ACL-WOA", "WOA+C3"), ("WOA+C3", "WOA")]
        ps = [mannwhitneyu(g[g.algo == a].error, g[g.algo == b].error).pvalue for a, b in pairs]
        ph = holm(ps)
        for (a, b), p, q in zip(pairs, ps, ph):
            ma, mb = g[g.algo == a].error.median(), g[g.algo == b].error.median()
            rows.append(dict(suite=suite, dim=dim, func=f, ref=a, other=b, p=p, p_holm=q,
                             sign="+" if (q < 0.05 and ma < mb) else ("-" if q < 0.05 else "=")))
    pp = [wilcoxon(means["ACL-WOA"], means["WOA+C3"]).pvalue, wilcoxon(means["WOA+C3"], means["WOA"]).pvalue]
    for (a, b), p, q in zip([("ACL-WOA", "WOA+C3"), ("WOA+C3", "WOA")], pp, holm(pp)):
        wil.append(dict(suite=suite, dim=dim, ref=a, other=b, p=p, p_holm=q,
                        ref_better_on=int((means[a] < means[b]).sum()), n_functions=len(means)))
    rk = means.rank(axis=1).mean()
    ranks[f"{suite}_D{dim}"] = dict(rk.round(3)) | {"friedman_p": float(friedmanchisquare(*[means[k] for k in means]).pvalue)}
r = pd.DataFrame(rows); w = pd.DataFrame(wil)
wtl = r.groupby(["suite", "dim", "ref", "other"]).sign.value_counts().unstack(fill_value=0).reset_index()
r.to_csv(T / "E4b_woa_c3_function_tests.csv", index=False); w.to_csv(T / "E4b_woa_c3_wilcoxon.csv", index=False); wtl.to_csv(T / "E4b_woa_c3_wtl.csv", index=False)
json.dump(ranks, open(T / "E4b_woa_c3_ranks.json", "w"), indent=1)
print(wtl.to_string()); print(w.round(6).to_string()); print(json.dumps(ranks, indent=1))
