"""Baseline metaheuristics, re-implemented from their original descriptions.

Every algorithm uses the same Problem object (identical FE budget) and drives its
schedules by budget progress tau = FE/MaxFE instead of an iteration counter, so
algorithms that spend more than N evaluations per iteration are not advantaged.

WOA  Mirjalili & Lewis (2016)          GWO  Mirjalili et al. (2014)
PSO  Shi & Eberhart inertia-weight     GA   real-coded GA, tournament + SBX + polynomial mutation
HHO  Heidari et al. (2019)             SSA  Salp Swarm Algorithm, Mirjalili et al. (2017)
MPA  Faramarzi et al. (2020)           AOA  Arithmetic Optimization Algorithm, Abualigah et al. (2021)
SMA  Slime Mould Algorithm, Li et al. (2020)
IWOA Liu et al. (2022, PLOS ONE 17:e0267041)   LSWOA Wei et al. (2025, PLOS ONE 20:e0322058)
CWOA Kaur & Arora (2018, J Comput Des Eng 5:275-284), tent-map variant (the map the authors found best)
"""
from __future__ import annotations

import math
import numpy as np
from scipy.stats import skewnorm

from .chaos import levy
from .core import random_init


def _best(X, F):
    i = int(np.argmin(F))
    return X[i].copy(), F[i]


# ============================================================================= WOA
def woa(problem, rng, pop=30, b=1.0):
    N = pop
    X = random_init(N, problem, rng)
    F = problem.evaluate(X)
    Xs, fs = _best(X, F)
    while not problem.exhausted:
        a = 2.0 * (1 - problem.tau)
        Xn = np.empty_like(X)
        for i in range(N):
            A = 2 * a * rng.random() - a
            C = 2 * rng.random()
            if rng.random() < 0.5:
                if abs(A) < 1:
                    Xn[i] = Xs - A * np.abs(C * Xs - X[i])
                else:
                    Xr = X[rng.integers(N)]
                    Xn[i] = Xr - A * np.abs(C * Xr - X[i])
            else:
                l = rng.uniform(-1, 1)
                Xn[i] = np.abs(Xs - X[i]) * np.exp(b * l) * np.cos(2 * np.pi * l) + Xs
        X = problem.clip(Xn)
        F = problem.evaluate(X)
        x, f = _best(X, F)
        if f < fs:
            Xs, fs = x, f
    return problem.result()


# ============================================================================= GWO
def gwo(problem, rng, pop=30):
    N, D = pop, problem.dim
    X = random_init(N, problem, rng)
    F = problem.evaluate(X)
    o = np.argsort(F)
    lead = [X[o[k]].copy() for k in range(3)]
    lf = [F[o[k]] for k in range(3)]
    while not problem.exhausted:
        a = 2.0 * (1 - problem.tau)
        Xn = np.zeros_like(X)
        for L in lead:
            A = 2 * a * rng.random((N, D)) - a
            C = 2 * rng.random((N, D))
            Xn += L - A * np.abs(C * L - X)
        X = problem.clip(Xn / 3.0)
        F = problem.evaluate(X)
        allX = np.vstack([np.array(lead), X])
        allF = np.concatenate([lf, F])
        o = np.argsort(allF)
        lead = [allX[o[k]].copy() for k in range(3)]
        lf = [allF[o[k]] for k in range(3)]
    return problem.result()


# ============================================================================= PSO
def pso(problem, rng, pop=30, w_max=0.9, w_min=0.4, c1=2.0, c2=2.0, vfrac=0.2):
    N, D = pop, problem.dim
    X = random_init(N, problem, rng)
    vmax = vfrac * (problem.ub - problem.lb)
    V = rng.uniform(-vmax, vmax, (N, D))
    F = problem.evaluate(X)
    Pb, Pf = X.copy(), F.copy()
    G, gf = _best(X, F)
    while not problem.exhausted:
        w = w_max - (w_max - w_min) * problem.tau
        V = w * V + c1 * rng.random((N, D)) * (Pb - X) + c2 * rng.random((N, D)) * (G - X)
        V = np.clip(V, -vmax, vmax)
        X = problem.clip(X + V)
        F = problem.evaluate(X)
        imp = F < Pf
        Pb[imp], Pf[imp] = X[imp], F[imp]
        x, f = _best(Pb, Pf)
        if f < gf:
            G, gf = x, f
    return problem.result()


# ============================================================================= GA
def ga(problem, rng, pop=30, pc=0.9, eta_c=20.0, eta_m=20.0, elite=1):
    N, D = pop, problem.dim
    lb, ub = problem.lb, problem.ub
    pm = 1.0 / D
    X = random_init(N, problem, rng)
    F = problem.evaluate(X)

    def tour():
        i, j = rng.integers(N, size=2)
        return i if F[i] < F[j] else j

    while not problem.exhausted:
        kids = []
        while len(kids) < N - elite:
            p1, p2 = X[tour()], X[tour()]
            c1, c2 = p1.copy(), p2.copy()
            if rng.random() < pc:  # SBX
                u = rng.random(D)
                beta = np.where(u <= 0.5, (2 * u) ** (1 / (eta_c + 1)), (1 / (2 * (1 - u))) ** (1 / (eta_c + 1)))
                c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
                c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
            for c in (c1, c2):  # polynomial mutation
                m = rng.random(D) < pm
                if m.any():
                    u = rng.random(D)
                    delta = np.where(u < 0.5, (2 * u) ** (1 / (eta_m + 1)) - 1, 1 - (2 * (1 - u)) ** (1 / (eta_m + 1)))
                    c[m] = c[m] + delta[m] * (ub[m] - lb[m])
                kids.append(np.clip(c, lb, ub))
        kids = np.array(kids[: N - elite])
        Fk = problem.evaluate(kids)
        o = np.argsort(F)[:elite]
        X = np.vstack([X[o], kids])
        F = np.concatenate([F[o], Fk])
    return problem.result()


# ============================================================================= HHO
def hho(problem, rng, pop=30, beta=1.5):
    N, D = pop, problem.dim
    lb, ub = problem.lb, problem.ub
    X = random_init(N, problem, rng)
    F = problem.evaluate(X)
    Xr_, fr = _best(X, F)
    while not problem.exhausted:
        tau = problem.tau
        Xm = X.mean(0)
        for i in range(N):
            if problem.exhausted:
                break
            E0 = 2 * rng.random() - 1
            E = 2 * E0 * (1 - tau)
            if abs(E) >= 1:  # exploration
                q = rng.random()
                if q >= 0.5:
                    Xk = X[rng.integers(N)]
                    X[i] = Xk - rng.random() * np.abs(Xk - 2 * rng.random() * X[i])
                else:
                    X[i] = (Xr_ - Xm) - rng.random() * (lb + rng.random() * (ub - lb))
                X[i] = problem.clip(X[i])
                F[i] = problem.evaluate(X[i])[0]
            else:
                r = rng.random()
                J = 2 * (1 - rng.random())
                if r >= 0.5 and abs(E) >= 0.5:      # soft besiege
                    X[i] = (Xr_ - X[i]) - E * np.abs(J * Xr_ - X[i])
                    X[i] = problem.clip(X[i]); F[i] = problem.evaluate(X[i])[0]
                elif r >= 0.5 and abs(E) < 0.5:     # hard besiege
                    X[i] = Xr_ - E * np.abs(Xr_ - X[i])
                    X[i] = problem.clip(X[i]); F[i] = problem.evaluate(X[i])[0]
                else:                                # progressive rapid dives
                    if abs(E) >= 0.5:
                        Y = Xr_ - E * np.abs(J * Xr_ - X[i])
                    else:
                        Y = Xr_ - E * np.abs(J * Xr_ - Xm)
                    Y = problem.clip(Y)
                    fy = problem.evaluate(Y)[0]
                    if fy < F[i]:
                        X[i], F[i] = Y, fy
                    else:
                        Z = problem.clip(Y + rng.random(D) * levy(D, beta, rng))
                        fz = problem.evaluate(Z)[0]
                        if fz < F[i]:
                            X[i], F[i] = Z, fz
            if F[i] < fr:
                Xr_, fr = X[i].copy(), F[i]
    return problem.result()


# ============================================================================= SSA (salp swarm)
def ssa(problem, rng, pop=30):
    N, D = pop, problem.dim
    lb, ub = problem.lb, problem.ub
    X = random_init(N, problem, rng)
    F = problem.evaluate(X)
    Fd, ff = _best(X, F)
    while not problem.exhausted:
        c1 = 2 * math.exp(-((4 * problem.tau) ** 2))
        for i in range(N):
            if i < N // 2:
                c2, c3 = rng.random(D), rng.random(D)
                step = c1 * ((ub - lb) * c2 + lb)
                X[i] = np.where(c3 >= 0.5, Fd + step, Fd - step)
            else:
                X[i] = 0.5 * (X[i] + X[i - 1])
        X = problem.clip(X)
        F = problem.evaluate(X)
        x, f = _best(X, F)
        if f < ff:
            Fd, ff = x, f
    return problem.result()


# ============================================================================= MPA
def mpa(problem, rng, pop=30, FADs=0.2, P=0.5, beta=1.5):
    N, D = pop, problem.dim
    lb, ub = problem.lb, problem.ub
    X = random_init(N, problem, rng)
    F = problem.evaluate(X)
    top, ft = _best(X, F)
    Xold, Fold = X.copy(), F.copy()
    while not problem.exhausted:
        tau = problem.tau
        CF = (1 - tau) ** (2 * tau)
        Elite = np.tile(top, (N, 1))
        RL = 0.05 * levy((N, D), beta, rng)
        RB = rng.normal(size=(N, D))
        R = rng.random((N, D))
        if tau < 1 / 3:
            step = RB * (Elite - RB * X)
            X = X + P * R * step
        elif tau < 2 / 3:
            h = N // 2
            step1 = RL[:h] * (Elite[:h] - RL[:h] * X[:h])
            X[:h] = X[:h] + P * R[:h] * step1
            step2 = RB[h:] * (RB[h:] * Elite[h:] - X[h:])
            X[h:] = Elite[h:] + P * CF * step2
        else:
            step = RL * (RL * Elite - X)
            X = Elite + P * CF * step
        X = problem.clip(X)
        F = problem.evaluate(X)
        # marine memory
        keep = Fold < F
        X[keep], F[keep] = Xold[keep], Fold[keep]
        x, f = _best(X, F)
        if f < ft:
            top, ft = x, f
        Xold, Fold = X.copy(), F.copy()
        if problem.exhausted:
            break
        # FADs effect
        if rng.random() < FADs:
            U = rng.random((N, D)) < FADs
            X = X + CF * ((lb + rng.random((N, D)) * (ub - lb)) * U)
        else:
            r = rng.random()
            p1, p2 = rng.permutation(N), rng.permutation(N)
            X = X + (FADs * (1 - r) + r) * (X[p1] - X[p2])
        X = problem.clip(X)
        F = problem.evaluate(X)
        keep = Fold < F
        X[keep], F[keep] = Xold[keep], Fold[keep]
        x, f = _best(X, F)
        if f < ft:
            top, ft = x, f
        Xold, Fold = X.copy(), F.copy()
    return problem.result()


# ============================================================================= AOA (arithmetic)
def aoa(problem, rng, pop=30, moa_min=0.2, moa_max=1.0, alpha=5.0, mu=0.499):
    N, D = pop, problem.dim
    lb, ub = problem.lb, problem.ub
    eps = np.finfo(float).eps
    X = random_init(N, problem, rng)
    F = problem.evaluate(X)
    B, fb = _best(X, F)
    while not problem.exhausted:
        tau = problem.tau
        MOA = moa_min + tau * (moa_max - moa_min)
        MOP = 1 - tau ** (1 / alpha)
        r1, r2, r3 = rng.random((N, D)), rng.random((N, D)), rng.random((N, D))
        scale = (ub - lb) * mu + lb
        div = B / (MOP + eps) * scale
        mul = B * MOP * scale
        sub = B - MOP * scale
        add = B + MOP * scale
        Xn = np.where(r1 > MOA, np.where(r2 > 0.5, div, mul), np.where(r3 > 0.5, sub, add))
        Xn = problem.clip(Xn)
        Fn = problem.evaluate(Xn)
        imp = Fn < F
        X[imp], F[imp] = Xn[imp], Fn[imp]
        x, f = _best(X, F)
        if f < fb:
            B, fb = x, f
    return problem.result()


# ============================================================================= SMA
def sma(problem, rng, pop=30, z=0.03):
    N, D = pop, problem.dim
    lb, ub = problem.lb, problem.ub
    X = random_init(N, problem, rng)
    F = problem.evaluate(X)
    B, fb = _best(X, F)
    while not problem.exhausted:
        tau = min(problem.tau, 1 - 1e-9)
        o = np.argsort(F)
        bF, wF = F[o[0]], F[o[-1]]
        denom = (bF - wF) - 1e-300
        W = np.ones((N, D))
        half = N // 2
        for rank, i in enumerate(o):
            val = np.log10((bF - F[i]) / denom + 1)
            r = rng.random(D)
            W[i] = 1 + r * val if rank < half else 1 - r * val
        a = np.arctanh(1 - tau)
        b = 1 - tau
        Xn = np.empty_like(X)
        for i in range(N):
            if rng.random() < z:
                Xn[i] = lb + rng.random(D) * (ub - lb)
                continue
            p = np.tanh(abs(F[i] - fb))
            vb = rng.uniform(-a, a, D)
            vc = rng.uniform(-b, b, D)
            A_, B_ = X[rng.integers(N)], X[rng.integers(N)]
            r = rng.random(D)
            Xn[i] = np.where(r < p, B + vb * (W[i] * A_ - B_), vc * X[i])
        X = problem.clip(Xn)
        F = problem.evaluate(X)
        x, f = _best(X, F)
        if f < fb:
            B, fb = x, f
    return problem.result()


# ============================================================================= IWOA (Liu et al. 2022)
def iwoa(problem, rng, pop=30, b=1.0):
    """IWOA of Liu et al., PLOS ONE 17(5):e0267041 (2022), DOI 10.1371/journal.pone.0267041.

    Implemented as printed, with two documented corrections of evident typos:
    (i) Eq. 14 clamps p to [0, 1]; (ii) elite opposition compares candidates per individual.
    The paper's IKNN classifier is not used: all selectors share the same fitness (fair comparison)."""
    N, D = pop, problem.dim
    lb, ub = problem.lb, problem.ub
    # chaotic (Gauss/mouse) initialisation, Eq. 9
    x = rng.uniform(0.01, 0.99, D)
    Z = np.empty((N, D))
    for i in range(N):
        x = np.where(x == 0, 1.0, np.mod(1.0 / np.maximum(x, 1e-12), 1.0))
        x = np.where(x < 1e-6, rng.uniform(0.01, 0.99, D), x)
        Z[i] = x
    X1 = lb + Z * (ub - lb)
    F1 = problem.evaluate(X1)
    # elite opposition (Eqs. 10-12) with dynamic bounds
    dlb, dub = X1.min(0), X1.max(0)
    X2 = rng.random((N, 1)) * (dlb + dub) - X1
    bad = (X2 < lb) | (X2 > ub)
    X2 = np.where(bad, lb + rng.random((N, D)) * (ub - lb), X2)
    F2 = problem.evaluate(X2)
    keep2 = F2 < F1
    X = np.where(keep2[:, None], X2, X1)
    F = np.where(keep2, F2, F1)
    Xs, fs = _best(X, F)
    while not problem.exhausted:
        t = problem.tau  # t / t_max
        if t <= 0.5:
            a = 1.0 / (1.0 + math.exp((t - 0.25) / 0.025)) + 1.0     # Eq. 15 (first branch)
        else:
            a = 1.0 - 2.0 * t                                          # Eq. 15 (second branch)
        w = 0.8 * math.cos(math.pi / 2 * t) + 0.2                      # Eq. 18
        if t <= 0.25:
            p = skewnorm.rvs(0.1, loc=0.75, scale=0.5, random_state=rng)
        elif t < 0.5:
            p = rng.random()
        else:
            p = skewnorm.rvs(0.1, loc=0.25, scale=0.5, random_state=rng)
        p = float(np.clip(p, 0, 1))                                     # Eq. 14 (corrected)
        Xn = np.empty_like(X)
        for i in range(N):
            A = 2 * a * rng.random() - a
            C = 2 * rng.random() * skewnorm.rvs(0.1, loc=1.0, scale=0.7, random_state=rng)  # Eq. 16
            if p < 0.5:
                if abs(A) < 1:
                    Xn[i] = Xs - A * np.abs(C * Xs - X[i]) * w                # Eq. 17/19
                else:
                    Xr = X[rng.integers(N)]
                    Xn[i] = Xr - A * np.abs(C * Xr - X[i])                    # Algorithm 2
            else:
                l = rng.uniform(-1, 1)
                Xn[i] = np.abs(Xs - X[i]) * np.exp(b * l) * np.cos(2 * np.pi * l) + Xs
        X = problem.clip(Xn)
        F = problem.evaluate(X)
        x_, f_ = _best(X, F)
        if f_ < fs:
            Xs, fs = x_, f_
    return problem.result()


# ============================================================================= LSWOA (Wei et al. 2025)
def _good_nodes(N, D, lb, ub):
    # Good-point set: p(k) = ({k r_1}, ..., {k r_D}), r_j = 2 cos(2 pi j / q), q smallest prime >= 2D + 3
    def is_prime(n):
        return n > 1 and all(n % k for k in range(2, int(n ** 0.5) + 1))

    q = 2 * D + 3
    while not is_prime(q):
        q += 1
    j = np.arange(1, D + 1)
    r = 2 * np.cos(2 * np.pi * j / q)
    k = np.arange(1, N + 1)[:, None]
    P = np.mod(k * r[None, :], 1.0)
    return lb + P * (ub - lb)


def lswoa(problem, rng, pop=30, k1=20.0, k2=25.0, b=1.0, beta=1.5, kz=1.0):
    """LSWOA of Wei et al., PLOS ONE 20(9):e0322058 (2025), DOI 10.1371/journal.pone.0322058.
    The constant k of Eq. 22 is not given in the paper; kz = 1 is used (documented)."""
    N, D = pop, problem.dim
    X = problem.clip(_good_nodes(N, D, problem.lb, problem.ub))
    F = problem.evaluate(X)
    Xs, fs = _best(X, F)
    while not problem.exhausted:
        t = problem.tau
        a = 2 - 2 / (1 + math.exp(-k2 * (t - 0.5)))        # Eq. 32
        w = 0.9 / (1 + math.exp(-k1 * (t - 0.5)))          # Eq. 27
        a1 = -1 - t
        Zc = math.exp(kz * math.cos(math.pi * (1 - t)))    # Eq. 22
        Xn = np.empty_like(X)
        for i in range(N):
            A = 2 * a * rng.random() - a                    # scalar A, C per whale as in canonical WOA code
            C = 2 * rng.random()
            p = rng.random()
            if p < 0.5:
                if abs(A) < 1:                              # SEP, Eq. 19-21
                    Dv = np.abs(C * Xs - X[i])
                    L = 2 * rng.random(D) - 1
                    Xn[i] = Xs + np.exp(Zc * L) * np.cos(2 * np.pi * L) * np.abs(A * Dv)
                else:                                       # DGPS, Eq. 16-18
                    D1 = np.abs(C * Xs - X[i])
                    D2 = np.abs(Xs - X[i])
                    Xn[i] = Xs - A * D1 - w * D2 * rng.random(D)
            else:                                           # enhanced spiral with Lévy, Eq. 31
                l = (a1 - 1) * rng.random() + 1
                Dp = np.abs(Xs - X[i])
                Xn[i] = w * Xs * levy(D, beta, rng) + Dp * np.exp(b * l) * np.cos(2 * np.pi * l)
        X = problem.clip(Xn)
        F = problem.evaluate(X)
        x_, f_ = _best(X, F)
        if f_ < fs:
            Xs, fs = x_, f_
    return problem.result()

# ============================================================================= CWOA (Kaur & Arora 2018)
def _tent07(x):
    """Tent map as given by Kaur & Arora (2018, Table 1): x/0.7 if x < 0.7, (10/3)(1 - x) otherwise."""
    return x / 0.7 if x < 0.7 else (10.0 / 3.0) * (1.0 - x)


def cwoa(problem, rng, pop=30, b=1.0):
    """Chaotic WOA: the switching probability p of WOA is replaced by a chaotic sequence (tent map),
    updated once per iteration before the agent loop (their Algorithm 2).  Everything else is canonical WOA.
    Interpretation notes (documented in the Design Decisions Log):
      * the paper gives both x0 = 0.7 and a random x0; x0 = 0.7 reaches the fixed point 0 in two steps
        (0.7 -> 1.0 -> 0), so a random x0 in (0, 1) is used;
      * if the orbit reaches 0 or 1 (a fixed point in floating point) it is re-seeded at random;
      * the chaotic value x is used as p in the WOA rule "if p < 0.5: encircle/search, else spiral",
        the reading stated in the abstract ("tune the key parameter p of WOA"); b = 1 as in canonical WOA."""
    N = pop
    X = random_init(N, problem, rng)
    F = problem.evaluate(X)
    Xs, fs = _best(X, F)
    x = rng.uniform(0.01, 0.99)
    while not problem.exhausted:
        x = _tent07(x)
        if x <= 1e-12 or x >= 1 - 1e-12:
            x = rng.uniform(0.01, 0.99)
        p = x
        a = 2.0 * (1 - problem.tau)
        Xn = np.empty_like(X)
        for i in range(N):
            A = 2 * a * rng.random() - a
            C = 2 * rng.random()
            if p < 0.5:
                if abs(A) < 1:
                    Xn[i] = Xs - A * np.abs(C * Xs - X[i])
                else:
                    Xr = X[rng.integers(N)]
                    Xn[i] = Xr - A * np.abs(C * Xr - X[i])
            else:
                l = rng.uniform(-1, 1)
                Xn[i] = np.abs(Xs - X[i]) * np.exp(b * l) * np.cos(2 * np.pi * l) + Xs
        X = problem.clip(Xn)
        F = problem.evaluate(X)
        xx, f = _best(X, F)
        if f < fs:
            Xs, fs = xx, f
    return problem.result()
