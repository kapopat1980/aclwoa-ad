import numpy as np
def make(seed=0, n_sub=60, spp=8, F=300, inf=15, effect=1.2):
    rng = np.random.default_rng(seed)
    y_sub = rng.integers(0, 3, n_sub); groups = np.repeat(np.arange(n_sub), spp); y = np.repeat(y_sub, spp)
    X = rng.normal(size=(n_sub*spp, F)) + 0.5*np.repeat(rng.normal(size=(n_sub, F)), spp, 0)  # subject effect
    pos = rng.permutation(F)[:inf]
    X[:, pos] += effect*y[:, None]*rng.normal(1, .3, inf)
    return X, y, groups, pos
