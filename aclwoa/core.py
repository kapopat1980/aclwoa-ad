"""Core abstractions shared by every optimiser.

All algorithms minimise.  Every call to ``Problem.evaluate`` is counted against a
fixed function-evaluation (FE) budget, so all algorithms are compared under an
identical budget regardless of how many evaluations they spend per iteration.
Schedules inside algorithms are driven by budget progress tau = FE / MaxFE in [0, 1].
"""
from __future__ import annotations

import time
import numpy as np


class Problem:
    """Batch objective with FE accounting and convergence logging.

    Parameters
    ----------
    func : callable(X: ndarray[n, d]) -> ndarray[n]
        Batch objective (minimisation).
    lb, ub : float or array
        Box bounds.
    dim : int
    max_fe : int
        Function-evaluation budget.
    n_checkpoints : int
        Number of equally spaced FE checkpoints at which best-so-far is logged.
    decoder : optional callable(X, tau, rng) -> X_eval
        Maps a continuous position to the representation actually evaluated
        (e.g. binary feature masks).  The decoded solution is what is stored as
        ``best_x``.
    """

    def __init__(self, func, lb, ub, dim, max_fe, n_checkpoints=100, decoder=None, rng=None, name="problem"):
        self.func = func
        self.dim = int(dim)
        self.lb = np.full(self.dim, lb, dtype=float) if np.isscalar(lb) else np.asarray(lb, float)
        self.ub = np.full(self.dim, ub, dtype=float) if np.isscalar(ub) else np.asarray(ub, float)
        self.max_fe = int(max_fe)
        self.fe = 0
        self.best_f = np.inf
        self.best_x = None
        self.decoder = decoder
        self.rng = rng if rng is not None else np.random.default_rng()
        self.name = name
        self.checkpoints = np.linspace(self.max_fe / n_checkpoints, self.max_fe, n_checkpoints).astype(int)
        self.curve = np.full(n_checkpoints, np.nan)
        self._ck = 0
        self.t0 = time.time()

    @property
    def tau(self) -> float:
        return min(1.0, self.fe / self.max_fe)

    @property
    def exhausted(self) -> bool:
        return self.fe >= self.max_fe

    def clip(self, X):
        return np.clip(X, self.lb, self.ub)

    def evaluate(self, X):
        """Evaluate a batch; rows beyond the remaining budget get +inf and are not counted."""
        X = np.atleast_2d(X)
        n = X.shape[0]
        out = np.full(n, np.inf)
        remaining = self.max_fe - self.fe
        if remaining <= 0:
            return out
        m = min(n, remaining)
        Xe = X[:m]
        if self.decoder is not None:
            Xe = self.decoder(Xe, self.tau, self.rng)
        f = np.asarray(self.func(Xe), dtype=float).reshape(-1)
        out[:m] = f
        # log per-evaluation so checkpoints are exact
        for i in range(m):
            self.fe += 1
            if f[i] < self.best_f:
                self.best_f = float(f[i])
                self.best_x = np.array(Xe[i], copy=True)
            while self._ck < len(self.checkpoints) and self.fe >= self.checkpoints[self._ck]:
                self.curve[self._ck] = self.best_f
                self._ck += 1
        return out

    def result(self):
        return {
            "best_f": self.best_f,
            "best_x": self.best_x,
            "fe": self.fe,
            "curve": self.curve.copy(),
            "time_s": time.time() - self.t0,
        }


def random_init(n, problem, rng):
    return problem.lb + rng.random((n, problem.dim)) * (problem.ub - problem.lb)
