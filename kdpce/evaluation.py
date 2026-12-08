"""Fidelity metrics, Monte-Carlo Sobol' estimation and explanation agreement."""
from __future__ import annotations

import numpy as np
from scipy.stats import kendalltau, spearmanr
from sklearn.metrics import accuracy_score, roc_auc_score


# ---------------------------------------------------------------------------
# Fidelity
# ---------------------------------------------------------------------------
def fidelity(t_logit: np.ndarray, s_logit: np.ndarray, y: np.ndarray | None = None) -> dict:
    """How well a student reproduces the teacher.

    * agreement: fraction of samples where student and teacher predict the
      same class (both logits thresholded at 0) -- decision-level fidelity;
    * r2 / rmse on the logits -- function-level fidelity;
    * accuracy / auc of the student w.r.t. the true labels (if y is given).
    """
    t, s = np.asarray(t_logit, float), np.asarray(s_logit, float)
    out = {
        "agreement": float(np.mean((t > 0) == (s > 0))),
        "r2": float(1 - np.sum((t - s) ** 2) / np.sum((t - t.mean()) ** 2)),
        "rmse": float(np.sqrt(np.mean((t - s) ** 2))),
    }
    if y is not None:
        out["accuracy"] = float(accuracy_score(y, (s > 0).astype(int)))
        out["auc"] = float(roc_auc_score(y, s))
    return out


def fidelity_by_confidence(t_logit, s_logit, edges=(0, 1, 2, 4, np.inf)) -> list[dict]:
    """Decision agreement stratified by teacher confidence |logit|."""
    t, s = np.asarray(t_logit), np.asarray(s_logit)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (np.abs(t) >= lo) & (np.abs(t) < hi)
        if m.sum() == 0:
            continue
        rows.append({"lo": float(lo), "hi": float(hi), "n": int(m.sum()),
                     "agreement": float(np.mean((t[m] > 0) == (s[m] > 0))),
                     "rmse": float(np.sqrt(np.mean((t[m] - s[m]) ** 2)))})
    return rows


def independent_resample(X, n=None, rng=None) -> np.ndarray:
    """Sample every column independently from its empirical marginal.

    This produces points with realistic marginals but *without* the feature
    dependence of the real data -- i.e. the product measure that PCE/Sobol'
    analysis implicitly assumes. Many such points lie off the data manifold.
    """
    rng = np.random.default_rng(rng)
    X = np.asarray(X, float)
    n = n or X.shape[0]
    return np.column_stack([rng.choice(X[:, j], size=n, replace=True) for j in range(X.shape[1])])


# ---------------------------------------------------------------------------
# Monte-Carlo Sobol' indices (model-agnostic reference)
# ---------------------------------------------------------------------------
def mc_sobol(f, X_ref, N: int = 4096, rng=0) -> dict:
    """Pick-freeze estimators under independent empirical marginals.

    First order: Saltelli et al. (2010);  total: Jansen (1999).
    Cost: N * (d + 2) evaluations of f.
    """
    rng = np.random.default_rng(rng)
    A = independent_resample(X_ref, N, rng)
    B = independent_resample(X_ref, N, rng)
    fA, fB = f(A), f(B)
    V = np.var(np.r_[fA, fB])
    d = A.shape[1]
    S, ST = np.zeros(d), np.zeros(d)
    for i in range(d):
        ABi = A.copy()
        ABi[:, i] = B[:, i]
        fABi = f(ABi)
        S[i] = np.mean(fB * (fABi - fA)) / V
        ST[i] = 0.5 * np.mean((fA - fABi) ** 2) / V
    return {"first": S, "total": ST, "variance": float(V)}


# ---------------------------------------------------------------------------
# Agreement between explanations
# ---------------------------------------------------------------------------
def topk_jaccard(a, b, k: int) -> float:
    A = set(np.argsort(-np.asarray(a))[:k])
    B = set(np.argsort(-np.asarray(b))[:k])
    return len(A & B) / len(A | B)


def agreement(importances: dict[str, np.ndarray], k: int) -> dict:
    """Pairwise rank agreement (Spearman, Kendall, top-k Jaccard)."""
    names = list(importances)
    out = {m: {n: {} for n in names} for m in ["spearman", "kendall", f"top{k}_jaccard"]}
    for a in names:
        for b in names:
            ia, ib = np.asarray(importances[a]), np.asarray(importances[b])
            out["spearman"][a][b] = float(spearmanr(ia, ib).statistic)
            out["kendall"][a][b] = float(kendalltau(ia, ib).statistic)
            out[f"top{k}_jaccard"][a][b] = float(topk_jaccard(ia, ib, k))
    return out
