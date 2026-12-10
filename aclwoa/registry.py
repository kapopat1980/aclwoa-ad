"""Single entry point: run any algorithm on a continuous or binary (feature-selection) problem."""
from __future__ import annotations

import numpy as np

from . import baselines as B
from .aclwoa import ABLATIONS, acl_woa
from .chaos import make_binary_decoder
from .core import Problem

ALGORITHMS = {
    "ACL-WOA": acl_woa,
    "WOA": B.woa,
    "GWO": B.gwo,
    "PSO": B.pso,
    "GA": B.ga,
    "HHO": B.hho,
    "SSA": B.ssa,
    "MPA": B.mpa,
    "AOA": B.aoa,
    "SMA": B.sma,
    "IWOA": B.iwoa,
    "LSWOA": B.lswoa,
    "CWOA": B.cwoa,
}

# binary search space bounds for feature selection
FS_BOUND = 6.0


def run_continuous(name, func, dim, lb, ub, max_fe, seed, pop=30, params=None):
    rng = np.random.default_rng(seed)
    prob = Problem(func, lb, ub, dim, max_fe, rng=rng, name=name)
    fn = ALGORITHMS[name.split("|")[0]]
    params = dict(params or {})
    return fn(prob, rng, pop=pop, **params)


def run_binary(name, fitness, n_features, max_fe, seed, pop=30, transfer=None, params=None):
    """Binary feature selection.  ACL-WOA defaults to the time-varying V-shaped transfer (C5);
    every baseline uses the S-shaped transfer (the most common choice in the binary literature)."""
    rng = np.random.default_rng(seed)
    base = name.split("|")[0]
    params = dict(params or {})
    if base == "ACL-WOA":
        # ACL-WOA handles its own binarisation (C5); transfer in {"VTV", "V", "S"}
        prob = Problem(fitness, -FS_BOUND, FS_BOUND, n_features, max_fe, rng=rng, name=name)
        return acl_woa(prob, rng, pop=pop, binary=transfer or "VTV", **params)
    prob = Problem(fitness, -FS_BOUND, FS_BOUND, n_features, max_fe, rng=rng,
                   decoder=make_binary_decoder(transfer or "S"), name=name)
    return ALGORITHMS[base](prob, rng, pop=pop, **params)


def ablation_variants():
    """Variant name -> (params, transfer) for E4 (feature-selection mode)."""
    out = {k: (v, "VTV") for k, v in ABLATIONS.items()}
    out["w/o C5 (fixed V)"] = ({}, "V")
    out["C5 replaced by S-shaped"] = ({}, "S")
    out["WOA + C5 only (w/o C1-C4)"] = (
        {"init": "random", "chaotic_params": False, "levy": False, "obl": False}, "VTV")
    out["WOA + C3 + C5 only (w/o C1, C2, C4)"] = (
        {"init": "random", "chaotic_params": False, "levy": True, "obl": False}, "VTV")
    out["w/o C1-C5 (plain WOA, S-shaped)"] = (
        {"init": "random", "chaotic_params": False, "levy": False, "obl": False}, "S")
    return out


def ablation_variants_continuous():
    """E4 on CEC functions (C5 is binary-only)."""
    out = dict(ABLATIONS)
    out["w/o C1-C4"] = {"init": "random", "chaotic_params": False, "levy": False, "obl": False}
    out["WOA + C3 only (w/o C1, C2, C4)"] = {"init": "random", "chaotic_params": False, "levy": True, "obl": False}
    return out
