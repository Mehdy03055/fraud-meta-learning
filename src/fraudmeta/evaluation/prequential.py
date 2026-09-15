"""Évaluation prequential (test-then-train) en contexte évolutif.

Trois stratégies de mise à jour sont comparables dans la même boucle :

- ``static``    : entraîné une fois, jamais mis à jour. Plancher.
- ``periodic``  : réentraîné tous les n lots, sans aucune détection.
                  C'est la baseline qui invalide la moitié de la
                  littérature sur le drift. Elle doit être battue.
- ``triggered`` : réentraîné uniquement quand un détecteur de drift
                  signale un changement. C'est la proposition du projet.

Le paramètre ``label_delay`` modélise le verification latency : en fraude,
les labels ne sont pas disponibles au moment de la prédiction. Les ignorer
produit des résultats qui ne tiennent pas en production.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

from .metrics import DetectionMetrics, evaluate
from .splits import prequential_batches


class Estimator(Protocol):
    """Interface minimale attendue d'un modèle."""

    def fit(self, X, y): ...
    def predict_proba(self, X): ...


class DriftDetector(Protocol):
    """Interface minimale attendue d'un détecteur de drift."""

    def update(self, value: float) -> bool: ...
    def reset(self) -> None: ...


@dataclass
class PrequentialResult:
    """Trace complète d'une exécution prequential."""

    strategy: str
    batch_metrics: list[DetectionMetrics] = field(default_factory=list)
    retrain_batches: list[int] = field(default_factory=list)
    n_retrains: int = 0
    train_time_s: float = 0.0

    @property
    def mean_pr_auc(self) -> float:
        return float(np.nanmean([m.pr_auc for m in self.batch_metrics]))

    @property
    def mean_f2(self) -> float:
        return float(np.nanmean([m.f2 for m in self.batch_metrics]))

    def __repr__(self) -> str:  # pragma: no cover - affichage
        return (
            f"{self.strategy}: PR-AUC={self.mean_pr_auc:.4f} "
            f"F2={self.mean_f2:.4f} réentraînements={self.n_retrains} "
            f"temps={self.train_time_s:.1f}s"
        )


def run_prequential(
    X,
    y,
    timestamps,
    model_factory: Callable[[], Estimator],
    strategy: str = "triggered",
    n_batches: int = 20,
    retrain_every: int = 5,
    detector: DriftDetector | None = None,
    label_delay: int = 0,
    threshold: float | None = None,
) -> PrequentialResult:
    """Exécute une boucle test-then-train.

    Args:
        X: matrice de features.
        y: labels binaires.
        timestamps: valeur temporelle de chaque observation.
        model_factory: fonction sans argument retournant un modèle neuf.
        strategy: "static", "periodic" ou "triggered".
        n_batches: nombre de lots temporels.
        retrain_every: période de réentraînement pour la stratégie periodic.
        detector: détecteur de drift, requis pour la stratégie triggered.
        label_delay: nombre de lots de retard avant que les labels d'un lot
            soient disponibles pour l'apprentissage.
        threshold: seuil de décision calibré en amont sur la validation.

    Returns:
        PrequentialResult contenant les métriques lot par lot.
    """
    import time

    if strategy not in {"static", "periodic", "triggered"}:
        raise ValueError(f"Stratégie inconnue : {strategy}")
    if strategy == "triggered" and detector is None:
        raise ValueError("La stratégie 'triggered' requiert un détecteur de drift.")

    X = np.asarray(X)
    y = np.asarray(y).astype(int)

    result = PrequentialResult(strategy=strategy)
    model: Estimator | None = None
    batches = list(prequential_batches(timestamps, n_batches=n_batches))

    for i, (history, batch) in enumerate(batches):
        # Labels réellement disponibles à cet instant, compte tenu du délai
        # de confirmation. C'est le point que la littérature escamote.
        if label_delay > 0:
            usable = history[: max(0, len(history) - label_delay * len(batch))]
        else:
            usable = history

        need_fit = model is None
        if not need_fit:
            if strategy == "periodic" and i % retrain_every == 0:
                need_fit = True
            elif strategy == "triggered" and result.batch_metrics:
                # Le détecteur est alimenté par l'erreur observée sur le
                # dernier lot dont les labels sont arrivés.
                signal = 1.0 - result.batch_metrics[-1].pr_auc
                if detector.update(signal):
                    need_fit = True
                    detector.reset()

        if need_fit and len(usable) > 0 and len(np.unique(y[usable])) > 1:
            t0 = time.perf_counter()
            model = model_factory()
            model.fit(X[usable], y[usable])
            result.train_time_s += time.perf_counter() - t0
            result.n_retrains += 1
            result.retrain_batches.append(i)

        if model is None:
            continue

        scores = model.predict_proba(X[batch])
        scores = scores[:, 1] if np.ndim(scores) > 1 else scores

        if len(np.unique(y[batch])) > 1:
            result.batch_metrics.append(evaluate(y[batch], scores, threshold=threshold))

    return result


def compare_strategies(
    X,
    y,
    timestamps,
    model_factory: Callable[[], Estimator],
    detector_factory: Callable[[], DriftDetector],
    **kwargs,
) -> dict[str, PrequentialResult]:
    """Lance les trois stratégies dans des conditions identiques.

    Si ``triggered`` ne bat pas ``periodic``, il faut le savoir maintenant.
    """
    results = {
        "static": run_prequential(X, y, timestamps, model_factory, strategy="static", **kwargs),
        "periodic": run_prequential(X, y, timestamps, model_factory, strategy="periodic", **kwargs),
        "triggered": run_prequential(
            X, y, timestamps, model_factory, strategy="triggered",
            detector=detector_factory(), **kwargs,
        ),
    }
    return results
