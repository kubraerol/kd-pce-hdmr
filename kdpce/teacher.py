"""Black-box teacher: a gradient-boosted tree ensemble (XGBoost).

The teacher is trained once with early stopping on the validation split, saved
to disk and re-loaded as a frozen booster. Students are distilled from its
*logit* (log-odds, i.e. the raw margin), which is a smooth, real-valued target
and carries more information than the hard 0/1 decision.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import xgboost as xgb


class FrozenTeacher:
    def __init__(self, booster: xgb.Booster):
        self.booster = booster

    def logit(self, X) -> np.ndarray:
        return self.booster.predict(xgb.DMatrix(np.asarray(X, float)), output_margin=True)

    def proba(self, X) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.logit(X)))

    def predict(self, X) -> np.ndarray:
        return (self.logit(X) > 0).astype(int)

    def tree_shap(self, X) -> np.ndarray:
        """Exact TreeSHAP values (Lundberg et al., 2020) in logit space, as
        implemented natively in XGBoost. Returns (n, d); the bias column is
        dropped."""
        contrib = self.booster.predict(xgb.DMatrix(np.asarray(X, float)), pred_contribs=True)
        return contrib[:, :-1]


def train_teacher(ds, path: Path, seed: int = 0) -> FrozenTeacher:
    params = dict(
        n_estimators=3000, learning_rate=0.03, max_depth=6, min_child_weight=1,
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, tree_method="hist",
        eval_metric="logloss", early_stopping_rounds=100, random_state=seed, n_jobs=-1,
    )
    clf = xgb.XGBClassifier(**params)
    clf.fit(ds.X_train, ds.y_train, eval_set=[(ds.X_val, ds.y_val)], verbose=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    clf.get_booster().save_model(str(path))
    return load_teacher(path)


def load_teacher(path: Path) -> FrozenTeacher:
    booster = xgb.Booster()
    booster.load_model(str(path))
    return FrozenTeacher(booster)
