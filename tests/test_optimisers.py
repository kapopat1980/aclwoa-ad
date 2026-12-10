import sys, time, warnings, numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
from opfunu.cec_based import cec2017
from aclwoa.registry import ALGORITHMS, run_continuous

def batch(f):
    return lambda X: np.array([f.evaluate(x) for x in X])

for fname in ["F12017", "F42017"]:   # official F1 bent cigar, official F5 rastrigin
    f = getattr(cec2017, fname)(ndim=10)
    for name in ALGORITHMS:
        t = time.time(); errs = []
        for s in range(3):
            r = run_continuous(name, batch(f), 10, -100, 100, 10000, seed=s)
            assert r["fe"] == 10000, (name, r["fe"])
            assert np.all(np.diff(r["curve"]) <= 1e-9), name
            errs.append(r["best_f"] - f.f_global)
        print(f"{fname} {name:8s} median err {np.median(errs):12.4g}  {time.time()-t:5.1f}s")
