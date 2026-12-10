import sys, warnings, numpy as np
warnings.filterwarnings("ignore"); sys.path.insert(0, ".")
from opfunu.cec_based import cec2017
from joblib import Parallel, delayed
from aclwoa.registry import run_continuous, ablation_variants_continuous
V = ablation_variants_continuous()
fns = {"F3(R)":"F42017","F6(R)":"F62017","F9":"F92017","F13(H)":"F132017","F21(C)":"F212017"}
def one(k, fn, s):
    f = getattr(cec2017, fn)(ndim=10)
    r = run_continuous("ACL-WOA", lambda X: np.array([f.evaluate(x) for x in X]), 10, -100, 100, 20000, seed=s, params=V[k])
    return k, fn, r["best_f"] - f.f_global
out = Parallel(n_jobs=2)(delayed(one)(k, fn, s) for k in V for fn in fns.values() for s in range(8))
import pandas as pd
df = pd.DataFrame(out, columns=["v","f","err"]).groupby(["v","f"]).err.mean().unstack()
print(df.round(1).to_string())
