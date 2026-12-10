"""Chaotic maps, Lévy flights (Mantegna) and transfer functions."""
from __future__ import annotations

import math
import numpy as np


# ----------------------------------------------------------------------------- chaotic maps
def logistic_map(x, mu=4.0):
    return mu * x * (1.0 - x)


def logistic_tent_map(x, r=3.8):
    """Hybrid logistic-tent (LTS) map, Zhou, Bao & Chen (2014) form:

    x_{n+1} = ( r x (1-x) + (4-r) x / 2 )      mod 1,  x < 0.5
    x_{n+1} = ( r x (1-x) + (4-r) (1-x) / 2 )  mod 1,  x >= 0.5
    with r in (0, 4].
    """
    x = np.asarray(x, dtype=float)
    lo = (r * x * (1 - x) + (4 - r) * x / 2.0) % 1.0
    hi = (r * x * (1 - x) + (4 - r) * (1 - x) / 2.0) % 1.0
    return np.where(x < 0.5, lo, hi)


def _sanitize(x):
    # avoid fixed points / degenerate values of the maps
    x = np.where((x <= 1e-12) | (x >= 1 - 1e-12) | np.isclose(x, 0.25) | np.isclose(x, 0.5) | np.isclose(x, 0.75),
                 x + 1e-3, x)
    return np.mod(x, 1.0)


def chaotic_matrix(n, d, kind, rng, burn_in=100, r=3.8):
    """n x d matrix in (0, 1). Each column is an independent chaotic orbit started from a random seed;
    rows are successive iterates (after burn-in)."""
    if kind == "random":
        return rng.random((n, d))
    x = rng.uniform(0.05, 0.95, size=d)
    f = (lambda v: logistic_tent_map(v, r)) if kind == "logistic_tent" else (lambda v: logistic_map(v))
    for _ in range(burn_in):
        x = _sanitize(f(x))
    out = np.empty((n, d))
    for i in range(n):
        x = _sanitize(f(x))
        out[i] = x
    return out


class ChaoticSequence:
    """Scalar chaotic sequence used for parameter control (C2)."""

    def __init__(self, rng, kind="logistic_tent", r=3.8, burn_in=100):
        self.kind, self.r = kind, r
        self.x = float(rng.uniform(0.05, 0.95))
        for _ in range(burn_in):
            self.next()

    def next(self):
        if self.kind == "logistic_tent":
            self.x = float(_sanitize(logistic_tent_map(np.array(self.x), self.r)))
        else:
            self.x = float(_sanitize(logistic_map(np.array(self.x))))
        return self.x


# ----------------------------------------------------------------------------- Lévy flight
def mantegna_sigma(beta):
    num = math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
    den = math.gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2)
    return (num / den) ** (1 / beta)


def levy(shape, beta, rng):
    """Mantegna's algorithm: L = u / |v|^(1/beta), u~N(0, sigma_u^2), v~N(0,1)."""
    su = mantegna_sigma(beta)
    u = rng.normal(0.0, su, size=shape)
    v = rng.normal(0.0, 1.0, size=shape)
    return u / np.abs(v) ** (1.0 / beta)


# ----------------------------------------------------------------------------- transfer functions
def s_shaped(x, tau=None):
    return 1.0 / (1.0 + np.exp(-x))


def v_shaped(x, tau=None):
    return np.abs(np.tanh(x))


def phi_schedule(tau, phi_max=4.0, phi_min=0.25):
    """Temperature of the time-varying V-shaped transfer function (decreases linearly with progress)."""
    return phi_max - (phi_max - phi_min) * tau


def v_shaped_tv(x, tau, phi_max=4.0, phi_min=0.25):
    """Time-varying V-shaped transfer: T(x, tau) = |tanh(x / phi(tau))|.

    Early (large phi): flat curve -> probabilities far from 0/1 -> stochastic, exploratory decoding.
    Late (small phi): steep curve -> near-deterministic decoding -> exploitation."""
    return np.abs(np.tanh(x / phi_schedule(tau, phi_max, phi_min)))


TRANSFER = {"S": s_shaped, "V": v_shaped, "VTV": v_shaped_tv}


def make_binary_decoder(kind="VTV", min_features=1):
    """Stateless stochastic binarisation: bit_j = 1 if rand < T(x_j, tau).
    Guarantees at least ``min_features`` selected features."""
    T = TRANSFER[kind]

    def decode(X, tau, rng):
        P = T(X, tau)
        B = rng.random(X.shape) < P
        empty = B.sum(1) < min_features
        for i in np.where(empty)[0]:
            B[i, np.argsort(-P[i])[:min_features]] = True
        return B

    return decode
