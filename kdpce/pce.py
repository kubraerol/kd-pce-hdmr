"""Sparse Polynomial Chaos Expansion (PCE) organised as an HDMR.

The student approximates a (teacher) function y = f(x) as

    f(x) ~= c_0 + sum_{alpha in A} c_alpha * Psi_alpha(u(x)),

where
  * u(x) maps every input feature to [-1, 1] through its empirical CDF
    (rank / quantile transform), so each u_j has a ~Uniform[-1, 1] marginal;
  * Psi_alpha(u) = prod_j phi_{alpha_j}(u_j) is a product of *orthonormal*
    Legendre polynomials (orthonormal w.r.t. Uniform[-1, 1]);
  * the multi-index alpha says which variables enter a term and with which
    degree. A term that involves only variable j belongs to the HDMR
    component f_j; a term that involves exactly {i, j} belongs to f_ij, etc.

Because the basis is orthonormal (under independent inputs), the variance of
the student is the sum of squared coefficients, and Sobol' indices are read
directly from the coefficients (Sudret, 2008):

    Var[f]   = sum_{alpha != 0} c_alpha^2
    S_j      = sum_{alpha: supp(alpha) == {j}}   c_alpha^2 / Var[f]
    S_T,j    = sum_{alpha: j in supp(alpha)}     c_alpha^2 / Var[f]

Sparsity: candidate terms are ranked with Least Angle Regression (LAR) and the
number of terms is chosen by the leave-one-out (LOO) error of an OLS re-fit on
the active set ("hybrid LAR", Blatman & Sudret, 2011).

High dimensions: with d = 166 features, all pairwise terms would give tens of
thousands of columns. We therefore use a two-stage *screening* step: a
main-effects-only PCE is fitted first, and interactions are only allowed among
the `n_interaction_vars` variables with the largest total Sobol' index
(a weak-heredity assumption).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import lars_path
from sklearn.preprocessing import QuantileTransformer

Term = tuple  # tuple of (variable_index, degree) pairs, e.g. ((0, 1), (3, 2))


# ---------------------------------------------------------------------------
# Basis
# ---------------------------------------------------------------------------
def legendre_orthonormal(u: np.ndarray, max_degree: int) -> np.ndarray:
    """Orthonormal Legendre polynomials phi_0..phi_p evaluated at u in [-1, 1].

    Uses the three-term recurrence  (k+1) P_{k+1} = (2k+1) u P_k - k P_{k-1}
    and rescales by sqrt(2k+1), so that E[phi_k^2] = 1 for u ~ U[-1, 1].
    Returns an array of shape (len(u), max_degree + 1).
    """
    u = np.asarray(u, dtype=float)
    P = np.empty((u.shape[0], max_degree + 1))
    P[:, 0] = 1.0
    if max_degree >= 1:
        P[:, 1] = u
    for k in range(1, max_degree):
        P[:, k + 1] = ((2 * k + 1) * u * P[:, k] - k * P[:, k - 1]) / (k + 1)
    P *= np.sqrt(2 * np.arange(max_degree + 1) + 1)
    return P


def build_terms(d: int, degree: int, max_order: int, interaction_pool=None) -> list[Term]:
    """Candidate multi-indices with total degree <= `degree` and at most
    `max_order` interacting variables. Main effects use all d variables;
    interactions only use variables in `interaction_pool` (all if None)."""
    terms: list[Term] = []
    for j in range(d):
        for p in range(1, degree + 1):
            terms.append(((j, p),))
    pool = sorted(range(d) if interaction_pool is None else interaction_pool)
    for r in range(2, max_order + 1):
        for vars_ in itertools.combinations(pool, r):
            for degs in itertools.product(range(1, degree + 1), repeat=r):
                if sum(degs) <= degree:
                    terms.append(tuple(zip(vars_, degs)))
    return terms


def design_matrix(U: np.ndarray, terms: list[Term], degree: int) -> np.ndarray:
    """Evaluate every term Psi_alpha on every row of U -> (n, len(terms))."""
    n, d = U.shape
    used = sorted({j for t in terms for j, _ in t})
    phi = {j: legendre_orthonormal(U[:, j], degree) for j in used}
    Psi = np.ones((n, len(terms)))
    for k, t in enumerate(terms):
        for j, p in t:
            Psi[:, k] *= phi[j][:, p]
    return Psi


def _ols_with_loo(Psi: np.ndarray, y: np.ndarray):
    """OLS fit with intercept; returns (intercept, coef, relative LOO error).

    LOO residuals of OLS have a closed form: e_i / (1 - h_i), with h_i the
    diagonal of the hat matrix, computed here from a thin QR decomposition.
    """
    X = np.column_stack([np.ones(len(y)), Psi])
    Q, R = np.linalg.qr(X)
    beta = np.linalg.solve(R, Q.T @ y)
    resid = y - X @ beta
    h = np.einsum("ij,ij->i", Q, Q)
    loo = np.mean((resid / np.clip(1.0 - h, 1e-8, None)) ** 2) / np.var(y)
    return beta[0], beta[1:], loo


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
@dataclass
class SparsePCE:
    degree: int = 3
    max_order: int = 2
    n_interaction_vars: int | None = None  # screening for high-dimensional data
    max_terms: int = 300  # maximum number of LAR steps
    n_k_grid: int = 25  # number of candidate model sizes evaluated with LOO
    n_quantiles: int = 1000
    random_state: int = 0

    # fitted attributes (set in fit)
    terms_: list = field(default_factory=list, init=False, repr=False)
    coef_: np.ndarray = field(default=None, init=False, repr=False)
    intercept_: float = field(default=0.0, init=False, repr=False)

    # -- input transform -------------------------------------------------------
    def _to_u(self, X) -> np.ndarray:
        q = self.qt_.transform(np.asarray(X, dtype=float))
        return np.clip(2.0 * q - 1.0, -1.0, 1.0)

    # -- fitting -------------------------------------------------------------
    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.n_features_in_ = X.shape[1]
        self.qt_ = QuantileTransformer(
            n_quantiles=min(self.n_quantiles, X.shape[0]),
            output_distribution="uniform",
            subsample=10**9,
            random_state=self.random_state,
        ).fit(X)
        U = self._to_u(X)
        d = U.shape[1]

        pool = None
        if self.max_order >= 2 and self.n_interaction_vars and self.n_interaction_vars < d:
            screen = SparsePCE(degree=self.degree, max_order=1, max_terms=self.max_terms,
                               n_k_grid=self.n_k_grid, n_quantiles=self.n_quantiles,
                               random_state=self.random_state)
            screen.qt_ = self.qt_
            screen._fit_u(U, y)
            pool = np.argsort(-screen.sobol()["total"])[: self.n_interaction_vars].tolist()
        self.interaction_pool_ = pool
        self._fit_u(U, y)
        return self

    def _fit_u(self, U, y):
        d = U.shape[1]
        self.n_features_in_ = d
        self.candidates_ = build_terms(d, self.degree, self.max_order, self.interaction_pool_
                                       if hasattr(self, "interaction_pool_") else None)
        Psi = design_matrix(U, self.candidates_, self.degree)

        # 1) LAR ranks candidate terms by order of entry into the model.
        Psi_c = Psi - Psi.mean(axis=0)
        y_c = y - y.mean()
        max_steps = min(self.max_terms, Psi.shape[1], Psi.shape[0] - 2)
        _, active, _ = lars_path(Psi_c, y_c, method="lar", max_iter=max_steps)
        self.lar_order_ = [int(a) for a in active]

        # 2) OLS re-fit on the first k entered terms; choose k by LOO error.
        K = len(self.lar_order_)
        ks = np.unique(np.round(np.geomspace(1, K, num=min(self.n_k_grid, K))).astype(int))
        self.k_grid_, self.loo_grid_ = [], []
        for k in ks:
            _, _, loo = _ols_with_loo(Psi[:, self.lar_order_[:k]], y)
            self.k_grid_.append(int(k))
            self.loo_grid_.append(float(loo))
        best_k = self.k_grid_[int(np.argmin(self.loo_grid_))]

        self._Psi_train, self._y_train = Psi, y  # kept to re-fit at other sizes
        self.set_n_terms(best_k)
        self.best_k_ = best_k
        return self

    def set_n_terms(self, k: int):
        """Re-fit (OLS) the model using only the first k terms selected by LAR."""
        idx = self.lar_order_[:k]
        c0, c, loo = _ols_with_loo(self._Psi_train[:, idx], self._y_train)
        self.terms_ = [self.candidates_[i] for i in idx]
        self.intercept_, self.coef_, self.loo_ = c0, c, loo
        return self

    def drop_training_cache(self):
        self._Psi_train = self._y_train = None
        return self

    # -- prediction ----------------------------------------------------------
    def predict(self, X) -> np.ndarray:
        U = self._to_u(X)
        return self.intercept_ + design_matrix(U, self.terms_, self.degree) @ self.coef_

    @property
    def n_terms(self) -> int:
        return len(self.terms_)

    @property
    def interaction_order(self) -> int:
        return max((len(t) for t in self.terms_), default=0)

    # -- explanations --------------------------------------------------------
    def sobol(self) -> dict:
        """First-order, total and second-order Sobol' indices from coefficients."""
        d = self.n_features_in_
        c2 = np.asarray(self.coef_) ** 2
        var = c2.sum()
        first, total = np.zeros(d), np.zeros(d)
        second: dict[tuple, float] = {}
        for ck, t in zip(c2, self.terms_):
            vars_ = tuple(j for j, _ in t)
            if len(vars_) == 1:
                first[vars_[0]] += ck
            elif len(vars_) == 2:
                second[vars_] = second.get(vars_, 0.0) + ck
            for j in vars_:
                total[j] += ck
        if var == 0:
            return {"first": first, "total": total, "second": {}, "variance": 0.0}
        return {
            "first": first / var,
            "total": total / var,
            "second": {k: v / var for k, v in second.items()},
            "variance": float(var),
            "mean": float(self.intercept_),
        }

    def main_effect(self, j: int, X_ref, n_grid: int = 200):
        """HDMR first-order component f_j evaluated on a grid of feature j,
        returned in the original units of x_j (for plotting)."""
        u = np.linspace(-1, 1, n_grid)
        phi = legendre_orthonormal(u, self.degree)
        fj = np.zeros(n_grid)
        for ck, t in zip(self.coef_, self.terms_):
            if len(t) == 1 and t[0][0] == j:
                fj += ck * phi[:, t[0][1]]
        # map u back to original units with the inverse quantile transform
        Q = np.tile(np.median(np.asarray(X_ref, float), axis=0), (n_grid, 1))
        Q = self.qt_.transform(Q)
        Q[:, j] = (u + 1) / 2
        x = self.qt_.inverse_transform(Q)[:, j]
        return x, fj
