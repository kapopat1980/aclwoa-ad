import sys, warnings, numpy as np
warnings.filterwarnings("ignore"); sys.path.insert(0, ".")
from aclwoa.fitness import KNNFitness
from aclwoa.registry import run_binary
rng = np.random.default_rng(0)
n_sub, spp, F, inf = 60, 8, 300, 15
y_sub = rng.integers(0, 3, n_sub); groups = np.repeat(np.arange(n_sub), spp); y = np.repeat(y_sub, spp)
X = rng.normal(size=(n_sub*spp, F)); X[:, :inf] += 1.2*y[:, None]*rng.normal(1, .3, inf)
fit = KNNFitness(X, y, groups, alpha=0.99)
for pmin,pmax in [(0.1,0.5),(0.2,1.0),(0.3,1.5),(0.5,2.0),(1.0,4.0)]:
  for md in [True, False]:
    r=[run_binary("ACL-WOA", fit, F, 1500, seed=s, params={"phi_min":pmin,"phi_max":pmax,"mixed_density":md}) for s in range(5)]
    print(pmin,pmax,md, "fit %.4f nsel %.1f"%(np.mean([x['best_f'] for x in r]), np.mean([x['best_x'].sum() for x in r])))
