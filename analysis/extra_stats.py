"""Additional descriptive analyses reported in the manuscript: ACL-WOA rank by CEC2017 function group,
and per-class recall of ACL-WOA on OASIS-1 from the pooled confusion matrix."""
import json, sys
from pathlib import Path
import pandas as pd, numpy as np
T = Path(sys.argv[1])
d = pd.read_csv(T / "E1_cec_mean_sd.csv")
grp = lambda f: ("unimodal (F1, F3)" if f in (1, 3) else "simple multimodal (F4-F10)" if f <= 10 else "hybrid (F11-F20)" if f <= 20 else "composition (F21-F30)")
out = {}
rows = []
for dim in (30, 50):
    s = d[(d.suite == "cec2017") & (d.dim == dim)].copy()
    s["fn"] = s.func.str[1:].astype(int)
    s["rank"] = s.groupby("func")["mean"].rank()
    a = s[s.algo == "ACL-WOA"].copy(); a["group"] = a.fn.map(grp)
    for g, x in a.groupby("group"):
        rows.append(dict(dim=dim, group=g, n_functions=len(x), acl_mean_rank=round(x["rank"].mean(), 2),
                         best_rank=int(x["rank"].min()), worst_rank=int(x["rank"].max())))
    w = s[s.algo == "WOA"]; rows_w = None
g = pd.DataFrame(rows); g.to_csv(T / "E1_aclwoa_rank_by_group.csv", index=False); print(g.to_string())
c = np.array(json.load(open(T / "numbers.json"))["E2_pooled_confusion"])
rec = c.diagonal() / c.sum(1); prec = c.diagonal() / np.maximum(c.sum(0), 1)
pc = pd.DataFrame({"class": ["CDR 0", "CDR 0.5", "CDR 1", "CDR 2"], "n_predictions": c.sum(1), "recall": rec.round(3), "precision": prec.round(3)})
pc.to_csv(T / "E2_aclwoa_per_class.csv", index=False); print(pc.to_string())
