"""CEC2017 / CEC2022 suites via opfunu, with a correction of opfunu's Schwefel function.

opfunu 1.0.x implements the z > 500 branch of the modified Schwefel function as
-(500 + fmod(|z|, 500)) * sin(sqrt(500 - fmod(|z|, 500))), whereas the official CEC C code uses
-(500 - fmod(z, 500)) * sin(sqrt(500 - fmod(z, 500))).  The sign error allows objective values
below the global optimum (negative errors), so we patch it with the official form before use.

Numbering: opfunu's CEC2017 list omits the official F2 (excluded by the CEC organisers because of
numerical instability) and renumbers; we report *official* numbering F1, F3, ..., F30.
"""
from __future__ import annotations

import warnings

import numpy as np

warnings.filterwarnings("ignore")
from opfunu.utils import operator as _op  # noqa: E402
from opfunu.cec_based import cec2017, cec2022  # noqa: E402


def _schwefel_official(x):
    z = np.asarray(x, dtype=float).ravel() + 4.209687462275036e02
    nx = z.size
    f = 0.0
    hi, lo = z > 500, z < -500
    mid = ~hi & ~lo
    zh = z[hi]
    f -= np.sum((500.0 - np.fmod(zh, 500)) * np.sin(np.sqrt(500.0 - np.fmod(zh, 500))))
    f += np.sum(((zh - 500.0) / 100.0) ** 2) / nx
    zl = z[lo]
    f -= np.sum((-500.0 + np.fmod(np.abs(zl), 500)) * np.sin(np.sqrt(500.0 - np.fmod(np.abs(zl), 500))))
    f += np.sum(((zl + 500.0) / 100.0) ** 2) / nx
    zm = z[mid]
    f -= np.sum(zm * np.sin(np.sqrt(np.abs(zm))))
    return f + 4.189828872724338e02 * nx


_op.modified_schwefel_func = _schwefel_official


def suite(name, dim):
    """Return list of (official_label, opfunu_object)."""
    out = []
    if name == "cec2017":
        official = [1] + list(range(3, 31))
        for i, o in zip(range(1, 30), official):
            out.append((f"F{o}", getattr(cec2017, f"F{i}2017")(ndim=dim)))
    elif name == "cec2022":
        for i in range(1, 13):
            out.append((f"F{i}", getattr(cec2022, f"F{i}2022")(ndim=dim)))
    else:
        raise ValueError(name)
    return out


def batch(fobj):
    return lambda X: np.array([fobj.evaluate(x) for x in X])
