import sys, warnings, numpy as np
warnings.filterwarnings("ignore"); sys.path.insert(0, "."); sys.path.insert(0, "tests")
from synth import make
from aclwoa.fitness import KNNFitness
from aclwoa.registry import run_binary, ablation_variants
from joblib import Parallel, delayed
X, y, g, pos = make(0); F = X.shape[1]
fit = KNNFitness(X, y, g, alpha=0.99, device="cpu")
V = ablation_variants()
def one(k, s):
    p, tr = V[k]; return k, run_binary("ACL-WOA", fit, F, 1500, seed=100+s, transfer=tr, params=p)["best_f"]
out = Parallel(n_jobs=2)(delayed(one)(k, s) for k in V for s in range(15))
import collections; d = collections.defaultdict(list)
for k, f in out: d[k].append(f)
for k in V: print(f"{k:34s} {np.mean(d[k]):.4f} ± {np.std(d[k]):.4f}")
