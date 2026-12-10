"""CEC2017 D = 30 at the official budget (MaxFE = 10000*D): same statistics as E1, plus WOA + C3 vs ACL-WOA,
and agreement with the 3000*D ranking."""
import glob, sys, json
from pathlib import Path
import pandas as pd, numpy as np
from scipy.stats import spearmanr, wilcoxon, mannwhitneyu
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import stats as S

Z, T = Path(sys.argv[1]), Path(sys.argv[2])
r = pd.concat(pd.read_csv(f) for f in glob.glob(str(Z / "official_shard*/results/cec_official/*/runs_shard*.csv")))
r["algo"] = r.algo.replace({"ACL-WOA[WOA + C3 only (w/o C1, C2, C4)]": "WOA+C3"})
r.to_csv(T / "E1off_all_runs.csv", index=False)
main = r[r.algo != "WOA+C3"]
out = {}
summ = main.groupby(["suite", "dim", "func", "algo"]).error.agg(["mean", "std", "median"]).reset_index()
summ.to_csv(T / "E1off_mean_sd.csv", index=False)
wide = summ.pivot(index="func", columns="algo", values="mean")
fr = S.friedman_nemenyi(wide, higher_is_better=False)
out["friedman_p"] = fr["p"]; out["cd"] = fr["cd"]; out["ranks"] = fr["ranks"].round(3).to_dict()
wtl = S.cec_wtl(main)
wt = wtl.groupby("algo").sign.value_counts().unstack(fill_value=0).reindex(columns=["+", "=", "-"], fill_value=0)
wt.to_csv(T / "E1off_wtl.csv"); out["wtl"] = {a: wt.loc[a].to_dict() for a in wt.index}
wx = S.wilcoxon_vs_ref(wide, "ACL-WOA", higher_is_better=False); wx.to_csv(T / "E1off_wilcoxon_holm.csv", index=False)
out["wilcoxon"] = wx[["baseline", "p_holm", "verdict"]].to_dict("records")
# agreement with the 3000*D ranking
old = json.load(open(T / "numbers.json"))["E1_cec2017_D30_ranks"]
k = sorted(old); out["spearman_vs_3000D"] = float(spearmanr([old[a] for a in k], [out["ranks"][a] for a in k]).correlation)
# WOA + C3 vs ACL-WOA (same seeds)
m = r[r.algo.isin(["ACL-WOA", "WOA+C3", "WOA"])].groupby(["func", "algo"]).error.mean().unstack()
signs = []
for f, g in r[r.algo.isin(["ACL-WOA", "WOA+C3"])].groupby("func"):
    a, b = g[g.algo == "ACL-WOA"].error, g[g.algo == "WOA+C3"].error
    p = mannwhitneyu(a, b).pvalue
    signs.append("=" if p >= 0.05 else ("+" if a.median() < b.median() else "-"))
out["acl_vs_woac3"] = dict(plus=signs.count("+"), tie=signs.count("="), minus=signs.count("-"),
                           wilcoxon_p=float(wilcoxon(m["ACL-WOA"], m["WOA+C3"]).pvalue), acl_better_mean=int((m["ACL-WOA"] < m["WOA+C3"]).sum()))
w14 = pd.concat([main, r[r.algo == "WOA+C3"]]).groupby(["func", "algo"]).error.mean().unstack()
rk14 = w14.rank(axis=1).mean().sort_values(); out["ranks14"] = rk14.round(3).to_dict()
json.dump(out, open(T / "E1off_numbers.json", "w"), indent=1)
print("Friedman p", fr["p"], "CD", fr["cd"]); print(sorted(out["ranks"].items(), key=lambda x: x[1]))
print("W/T/L", out["wtl"]); print(wx[["baseline", "p_holm", "verdict"]].to_string())
print("spearman", out["spearman_vs_3000D"]); print("ACL vs WOA+C3", out["acl_vs_woac3"]); print("rank14", list(rk14.round(2).items()))
