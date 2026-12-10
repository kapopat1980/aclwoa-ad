import sys, time, warnings, numpy as np
warnings.filterwarnings("ignore"); sys.path.insert(0, ".")
from aclwoa.fitness import KNNFitness
from aclwoa.registry import ALGORITHMS, run_binary, ablation_variants
rng = np.random.default_rng(0)
n_sub, spp, F, inf = 60, 8, 300, 15
y_sub = rng.integers(0, 3, n_sub); groups = np.repeat(np.arange(n_sub), spp); y = np.repeat(y_sub, spp)
X = rng.normal(size=(n_sub*spp, F)); X[:, :inf] += 1.2*y[:, None]*rng.normal(1, .3, inf)
fit = KNNFitness(X, y, groups, alpha=0.99)
print("all feats BA %.3f   informative-only BA %.3f" % (fit.balanced_accuracy(np.ones(F,bool)), fit.balanced_accuracy(np.r_[np.ones(inf,bool), np.zeros(F-inf,bool)])))
for name in ALGORITHMS:
    t=time.time(); r = run_binary(name, fit, F, 1500, seed=1)
    m = r["best_x"]; print(f"{name:8s} fit {r['best_f']:.4f} nsel {m.sum():3d} informative {m[:inf].sum():2d}  {time.time()-t:.1f}s")
for k,(p,tr) in ablation_variants().items():
    r = run_binary("ACL-WOA", fit, F, 1500, seed=1, transfer=tr, params=p); print(f"  {k:18s} fit {r['best_f']:.4f} nsel {r['best_x'].sum()}")
