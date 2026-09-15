"""Baselines de référence.

Aucune contribution du projet ne sera crédible tant qu'elle ne bat pas ces
trois modèles sur un split temporel honnête. Ils sont donc figés ici et ne
doivent pas être retouchés pour flatter les résultats.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class IsolationForestClassifier:
    """Adaptateur exposant predict_proba pour un détecteur non supervisé."""

    def __init__(self, **kwargs):
        self.model = IsolationForest(**kwargs)

    def fit(self, X, y=None):
        self.model.fit(X)
        return self

    def predict_proba(self, X):
        scores = -self.model.score_samples(X)
        lo, hi = scores.min(), scores.max()
        norm = (scores - lo) / (hi - lo) if hi > lo else np.zeros_like(scores)
        return np.column_stack([1 - norm, norm])


def _logistic(seed: int = 0):
    return Pipeline([
        ("scale", StandardScaler(with_mean=False)),
        ("clf", LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=seed,
        )),
    ])


def _xgboost(seed: int = 0):
    try:
        from xgboost import XGBClassifier
    except ImportError as exc:  # pragma: no cover
        raise ImportError("xgboost requis : pip install xgboost") from exc
    return XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="aucpr",
        tree_method="hist",
        random_state=seed,
        n_jobs=-1,
    )


def _isolation_forest(seed: int = 0):
    return IsolationForestClassifier(
        n_estimators=200, contamination="auto", random_state=seed, n_jobs=-1,
    )


BASELINES: dict[str, Callable[[int], object]] = {
    "logistic": _logistic,
    "xgboost": _xgboost,
    "isolation_forest": _isolation_forest,
}


def build_baseline(name: str, seed: int = 0):
    """Instancie une baseline par son nom."""
    if name not in BASELINES:
        raise KeyError(f"Baseline inconnue : {name}. Disponibles : {sorted(BASELINES)}")
    return BASELINES[name](seed)
