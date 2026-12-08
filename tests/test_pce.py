"""Sanity checks for the PCE student on functions with known Sobol' indices.

Run with:  python -m pytest tests -q
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kdpce.evaluation import mc_sobol  # noqa: E402
from kdpce.pce import SparsePCE, legendre_orthonormal  # noqa: E402


def test_legendre_orthonormal():
    u = np.random.default_rng(0).uniform(-1, 1, 400_000)
    P = legendre_orthonormal(u, 5)
    G = P.T @ P / len(u)
    assert np.allclose(G, np.eye(6), atol=1e-2)


def test_toy_example_sobol():
    """f = 2 + 3 x1 + x2 + 2 x1 x2 with x ~ U[-1,1]^2 (the hand-worked example):
    S1 = 3/3.778 = 0.794, S2 = 0.088, S12 = 0.118, ST1 = 0.912, ST2 = 0.206."""
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, (5000, 2))
    y = 2 + 3 * X[:, 0] + X[:, 1] + 2 * X[:, 0] * X[:, 1]
    m = SparsePCE(degree=3, max_order=2).fit(X, y)
    s = m.sobol()
    V = 3 + 1 / 3 + 4 / 9
    assert np.allclose(s["first"], [3 / V, (1 / 3) / V], atol=0.02)
    assert np.allclose(s["total"], [(3 + 4 / 9) / V, (1 / 3 + 4 / 9) / V], atol=0.02)
    assert abs(s["second"][(0, 1)] - (4 / 9) / V) < 0.02


def test_pure_interaction():
    """f = x1 * x2: no main effects, everything is interaction (S1 = 0, ST1 = 1)."""
    rng = np.random.default_rng(2)
    X = rng.uniform(-1, 1, (5000, 2))
    m = SparsePCE(degree=2, max_order=2).fit(X, X[:, 0] * X[:, 1])
    s = m.sobol()
    assert np.all(s["first"] < 0.02) and np.all(s["total"] > 0.98)


def test_ishigami_analytic_vs_mc():
    """Ishigami function: a standard GSA benchmark with known indices
    (S1=0.314, S2=0.442, S3=0, ST1=0.558, ST2=0.442, ST3=0.244)."""
    rng = np.random.default_rng(3)
    X = rng.uniform(-np.pi, np.pi, (8000, 3))

    def ishigami(Z):
        return np.sin(Z[:, 0]) + 7 * np.sin(Z[:, 1]) ** 2 + 0.1 * Z[:, 2] ** 4 * np.sin(Z[:, 0])

    m = SparsePCE(degree=12, max_order=3, max_terms=200).fit(X, ishigami(X))
    s = m.sobol()
    assert np.allclose(s["first"], [0.314, 0.442, 0.0], atol=0.03)
    assert np.allclose(s["total"], [0.558, 0.442, 0.244], atol=0.03)
    mc = mc_sobol(m.predict, X, N=20000, rng=0)
    assert np.allclose(mc["total"], s["total"], atol=0.03)
