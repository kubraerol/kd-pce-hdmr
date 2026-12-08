"""Second student: an Explainable Boosting Machine (GA2M) distilled from the
teacher's logits, following the "Distill-and-Compare" protocol of
Tan, Caruana, Hooker & Lou (AIES 2018).

An EBM is a generalised additive model with a small number of pairwise
interactions,  g(x) = b + sum_j h_j(x_j) + sum_{(i,j) in P} h_ij(x_i, x_j),
where every shape function h is a piecewise-constant lookup table learned by
cyclic gradient boosting (Lou et al., KDD 2012 / 2013).

For comparability with the PCE's Sobol' indices we use a *variance-based*
importance: the variance (over data) of each term's contribution, normalised
by the sum of term variances. Unlike in the PCE, EBM terms are not orthogonal,
so this is an approximation of a variance decomposition, not an exact one.
"""
from __future__ import annotations

import numpy as np
from interpret.glassbox import ExplainableBoostingRegressor


class EBMStudent:
    def __init__(self, interactions: int = 10, random_state: int = 0, **kwargs):
        self.interactions = interactions
        self.random_state = random_state
        self.kwargs = dict(outer_bags=8, n_jobs=-1)
        self.kwargs.update(kwargs)

    def fit(self, X, t):
        self.model = ExplainableBoostingRegressor(
            interactions=self.interactions, random_state=self.random_state, **self.kwargs
        )
        self.model.fit(np.asarray(X, float), np.asarray(t, float))
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def predict(self, X) -> np.ndarray:
        return self.model.predict(np.asarray(X, float))

    @property
    def term_features(self) -> list[tuple]:
        return [tuple(t) for t in self.model.term_features_]

    @property
    def n_terms(self) -> int:
        return len(self.term_features)

    @property
    def n_parameters(self) -> int:
        """Number of lookup-table cells over all shape functions."""
        return int(sum(np.asarray(s).size for s in self.model.term_scores_))

    def variance_importance(self, X) -> dict:
        contrib = self.model.eval_terms(np.asarray(X, float))  # (n, n_terms)
        v = contrib.var(axis=0)
        V = v.sum()
        d = self.n_features_in_
        first, total = np.zeros(d), np.zeros(d)
        for vk, feats in zip(v, self.term_features):
            if len(feats) == 1:
                first[feats[0]] += vk
            for j in feats:
                total[j] += vk
        return {"first": first / V, "total": total / V,
                "pairs": {tuple(f): float(vk / V) for vk, f in zip(v, self.term_features) if len(f) == 2}}

    def main_effect(self, j: int, X_ref, n_grid: int = 200):
        X_ref = np.asarray(X_ref, float)
        x = np.quantile(X_ref[:, j], np.linspace(0.0, 1.0, n_grid))
        Xg = np.tile(np.median(X_ref, axis=0), (n_grid, 1))
        Xg[:, j] = x
        k = self.term_features.index((j,))
        return x, self.model.eval_terms(Xg)[:, k]
