import sys, warnings, numpy as np
warnings.filterwarnings("ignore"); sys.path.insert(0, "."); sys.path.insert(0, "tests")
from synth import make
from aclwoa.fitness import KNNFitness
from aclwoa.registry import ALGORITHMS, run_binary, ablation_variants
X, y, g, pos = make(0); F = X.shape[1]
fit = KNNFitness(X, y, g, alpha=0.99)
m = np.zeros(F, bool); m[pos] = True
print("all BA %.3f  oracle BA %.3f" % (fit.balanced_accuracy(np.ones(F, bool)), fit.balanced_accuracy(m)))
def rep(lbl, **kw):
    r=[run_binary(seed=s, fitness=fit, n_features=F, max_fe=1500, **kw) for s in range(5)]
    print(f"{lbl:34s} fit {np.mean([x['best_f'] for x in r]):.4f}  nsel {np.mean([x['best_x'].sum() for x in r]):6.1f}  inf {np.mean([x['best_x'][pos].sum() for x in r]):4.1f}")
mode = sys.argv[1] if len(sys.argv) > 1 else "all"
if mode in ("all", "base"):
    for n in ALGORITHMS: rep(n, name=n)
if mode in ("all", "abl"):
    for k,(p,tr) in ablation_variants().items(): rep(k, name="ACL-WOA", transfer=tr, params=p)
