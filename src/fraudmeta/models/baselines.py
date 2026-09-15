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
    """Adaptateur exposant predict_proba pour un détecteur non supervisé.

    Le paramètre ``invert`` existe pour une raison documentée : sur Elliptic,
    la convention "anomalie = fraude" est fausse. Le ROC-AUC brut tombe à
    0,24, c'est-à-dire un signal systématiquement inversé. Les transactions
    illicites y ressemblent davantage au flux dense du réseau que les
    transactions licites, plus hétérogènes.

    Autrement dit, la prémisse "fraude = point aberrant", sur laquelle repose
    une part importante de la littérature en anomaly detection, ne tient pas
    sur ce jeu de données. C'est un résultat à rapporter, pas un bug à cacher.

    ``invert=True`` retourne le score pour obtenir un détecteur exploitable.
    Les deux versions doivent apparaître dans les résultats : la brute pour
    documenter le phénomène, l'inversée comme baseline honnête.
    """

    def __init__(self, invert: bool = False, **kwargs):
        self.invert = invert
        self.model = IsolationForest(**kwargs)

    def fit(self, X, y=None):
        self.model.fit(X)
        return self

    def predict_proba(self, X):
        scores = -self.model.score_samples(X)
        lo, hi = scores.min(), scores.max()
        norm = (scores - lo) / (hi - lo) if hi > lo else np.zeros_like(scores)
        if self.invert:
            norm = 1.0 - norm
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
        invert=False, n_estimators=200, contamination="auto",
        random_state=seed, n_jobs=-1,
    )


def _isolation_forest_inverted(seed: int = 0):
    return IsolationForestClassifier(
        invert=True, n_estimators=200, contamination="auto",
        random_state=seed, n_jobs=-1,
    )


BASELINES: dict[str, Callable[[int], object]] = {
    "logistic": _logistic,
    "xgboost": _xgboost,
    "isolation_forest": _isolation_forest,
    "isolation_forest_inverted": _isolation_forest_inverted,
}


def build_baseline(name: str, seed: int = 0):
    """Instancie une baseline par son nom."""
    if name not in BASELINES:
        raise KeyError(f"Baseline inconnue : {name}. Disponibles : {sorted(BASELINES)}")
    return BASELINES[name](seed)
