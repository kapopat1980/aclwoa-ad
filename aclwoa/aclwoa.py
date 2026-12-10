"""ACL-WOA: Adaptive Chaotic Lévy-flight Whale Optimization Algorithm (continuous and binary).

Components (each can be switched off for the ablation study, E4):
  C1  chaotic population initialisation (hybrid logistic-tent map; alternatives: logistic, random)
  C2  chaotic control of a (decay envelope), spiral constant b and switching probability p
  C3  adaptive Lévy-flight (Mantegna) step for stagnating whales; scale shrinks with progress and
      with distance from the population centroid; greedy acceptance
  C4  elite opposition-based learning on the worst 20 % every T_obl iterations; greedy acceptance
  C5  binary mode: reference-relative time-varying V-shaped transfer.  Every ACL-WOA move has the
      form X_new = X_ref + step (X_ref = leader, random whale, the whale itself (Lévy) or the
      opposed whale (OBL)).  Bits are B_new = B_ref XOR [rand < |tanh(step / phi(tau))|],
      phi(tau) = phi_min + (phi_max - phi_min) * tau  (flip rate falls as the search proceeds).
      Alternatives for E4: fixed V (phi constant) and stateless S-shaped (rand < sigmoid(x)).
  C6  fitness alpha*(1-BA) + (1-alpha)*|S|/|F|, alpha = 0.99 (fitness.py)
"""
from __future__ import annotations

import numpy as np

from .chaos import ChaoticSequence, chaotic_matrix, levy, s_shaped

DEFAULTS = dict(
    pop=30,
    init="logistic_tent",  # C1: logistic_tent | logistic | random
    chaotic_params=True,   # C2
    levy=True,             # C3
    obl=True,              # C4
    binary=None,           # C5: None (continuous) | "VTV" | "V" | "S"
    lt_r=3.8,
    a_mod=0.5,             # amplitude of chaotic modulation of a
    b_range=(0.5, 1.5),
    p_range=(0.3, 0.7),
    beta=1.5,              # Lévy index
    k_stag=5,              # stagnation threshold (iterations)
    s0=0.05,               # Lévy base scale (fraction of search range)
    T_obl=10,              # OBL period (iterations)
    worst_frac=0.2,
    elite_frac=0.1,
    phi_min=1.0,           # C5 time-varying V temperature range
    phi_max=4.0,
    phi_fixed=2.0,         # temperature of the fixed-V ablation
    mixed_density=True,    # binary C1: per-whale chaotic densities
)


class _Bits:
    """Binary bookkeeping for C5."""

    def __init__(self, kind, P, rng, span):
        self.kind, self.P, self.rng, self.span = kind, P, rng, span

    def phi(self, tau):
        if self.kind == "V":
            return self.P["phi_fixed"]
        return self.P["phi_min"] + (self.P["phi_max"] - self.P["phi_min"]) * tau

    def derive(self, B_ref, step, X_new, tau):
        if self.kind == "S":
            return self.rng.random(X_new.shape) < s_shaped(X_new)
        # step normalised by the search range so flip rates behave like mutation rates
        flip = self.rng.random(step.shape) < np.abs(np.tanh(step / (self.span * self.phi(tau))))
        return np.logical_xor(B_ref, flip)


def _nonempty(B, rng):
    B = np.atleast_2d(B)
    for i in np.where(B.sum(1) == 0)[0]:
        B[i, rng.integers(B.shape[1])] = True
    return B


def acl_woa(problem, rng, **kw):
    P = {**DEFAULTS, **kw}
    N, D = P["pop"], problem.dim
    lb, ub = problem.lb, problem.ub
    span = ub - lb
    bits = _Bits(P["binary"], P, rng, span) if P["binary"] else None

    def evaluate(X, B):
        return problem.evaluate(_nonempty(B, rng) if bits else X)

    # ---------------- C1: initialisation
    Z = chaotic_matrix(N, D, P["init"], rng, r=P["lt_r"])
    X = lb + Z * span
    # binary C1: each whale gets its own chaotic selection density rho_i in [0.05, 0.95]
    # (a second chaotic orbit), so the initial population spans sparse to dense subsets
    if bits:
        rho = 0.05 + 0.9 * chaotic_matrix(N, 1, P["init"], rng, r=P["lt_r"]) if P["mixed_density"] else np.full((N, 1), 0.5)
        B = Z < rho
    else:
        B = None
    if bits and bits.kind == "S":
        B = rng.random((N, D)) < s_shaped(X)
    F = evaluate(X, B)
    pbest = F.copy()
    stag = np.zeros(N, dtype=int)
    ib = int(np.argmin(F))
    Xs, fs = X[ib].copy(), F[ib]
    Bs = B[ib].copy() if bits else None

    seq_a = ChaoticSequence(rng, "logistic_tent", P["lt_r"])
    seq_b = ChaoticSequence(rng, "logistic_tent", P["lt_r"])
    seq_p = ChaoticSequence(rng, "logistic_tent", P["lt_r"])

    def refresh_best():
        nonlocal Xs, fs, Bs
        j = int(np.argmin(F))
        if F[j] < fs:
            Xs, fs = X[j].copy(), F[j]
            if bits:
                Bs = B[j].copy()

    it = 0
    while not problem.exhausted:
        tau = problem.tau
        # ---------------- C2: chaotic parameter control
        if P["chaotic_params"]:
            a = float(np.clip(2.0 * (1.0 - tau) * (1.0 - P["a_mod"] / 2 + P["a_mod"] * seq_a.next()), 0.0, 2.0))
            b = P["b_range"][0] + (P["b_range"][1] - P["b_range"][0]) * seq_b.next()
            p_sw = P["p_range"][0] + (P["p_range"][1] - P["p_range"][0]) * seq_p.next()
        else:
            a, b, p_sw = 2.0 * (1.0 - tau), 1.0, 0.5

        # ---------------- WOA moves, written as X_new = X_ref + step
        Xn = np.empty_like(X)
        Bn = np.empty_like(B) if bits else None
        for i in range(N):
            A = 2 * a * rng.random() - a
            C = 2 * rng.random()
            if rng.random() < p_sw:
                if abs(A) < 1:
                    ref, Bref = Xs, Bs
                else:
                    r = rng.integers(N)
                    ref, Bref = X[r], (B[r] if bits else None)
                step = -A * np.abs(C * ref - X[i])
            else:
                l = rng.uniform(-1, 1)
                ref, Bref = Xs, Bs
                step = np.abs(Xs - X[i]) * np.exp(b * l) * np.cos(2 * np.pi * l)
            Xn[i] = np.clip(ref + step, lb, ub)
            if bits:
                Bn[i] = bits.derive(Bref, step, Xn[i], tau)
        X, B = Xn, Bn
        F = evaluate(X, B)
        improved = F < pbest - 1e-12
        pbest = np.where(improved, F, pbest)
        stag = np.where(improved, 0, stag + 1)
        refresh_best()
        if problem.exhausted:
            break

        # ---------------- C3: adaptive Lévy flight for stagnating whales
        if P["levy"]:
            idx = np.where(stag >= P["k_stag"])[0]
            if idx.size:
                d = np.linalg.norm(X - X.mean(0), axis=1)
                s = P["s0"] * (1.0 - tau) * np.exp(-d[idx] / (d.mean() + 1e-12))
                step = s[:, None] * levy((idx.size, D), P["beta"], rng) * span
                Xl = np.clip(X[idx] + step, lb, ub)
                Bl = bits.derive(B[idx], step, Xl, tau) if bits else None
                Fl = evaluate(Xl, Bl)
                acc = Fl < F[idx]
                X[idx[acc]], F[idx[acc]] = Xl[acc], Fl[acc]
                if bits:
                    B[idx[acc]] = Bl[acc]
                pbest[idx] = np.minimum(pbest[idx], Fl)
                stag[idx] = 0
                refresh_best()
                if problem.exhausted:
                    break

        # ---------------- C4: elite opposition-based learning
        it += 1
        if P["obl"] and it % P["T_obl"] == 0:
            order = np.argsort(F)
            ne = max(2, int(np.ceil(P["elite_frac"] * N)))
            nw = max(1, int(np.ceil(P["worst_frac"] * N)))
            elite = X[order[:ne]]
            da, db = elite.min(0), elite.max(0)
            w = order[-nw:]
            Xo = rng.random((nw, 1)) * (da + db) - X[w]
            bad = (Xo < lb) | (Xo > ub)
            Xo = np.where(bad, da + rng.random(Xo.shape) * (db - da), Xo)
            Bo = bits.derive(B[w], Xo - X[w], Xo, tau) if bits else None
            Fo = evaluate(Xo, Bo)
            acc = Fo < F[w]
            X[w[acc]], F[w[acc]] = Xo[acc], Fo[acc]
            if bits:
                B[w[acc]] = Bo[acc]
            pbest[w] = np.minimum(pbest[w], Fo)
            refresh_best()
    return problem.result()


ABLATIONS = {
    "ACL-WOA": {},
    "w/o C1 (random init)": {"init": "random"},
    "C1 logistic only": {"init": "logistic"},
    "w/o C2 (linear a, b=1, p=0.5)": {"chaotic_params": False},
    "w/o C3 (no Levy)": {"levy": False},
    "w/o C4 (no OBL)": {"obl": False},
}
