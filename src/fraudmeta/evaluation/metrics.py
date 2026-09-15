"""Métriques adaptées à la détection de fraude sur données déséquilibrées.

Choix assumés :
- ROC-AUC est calculé mais ne doit jamais servir de métrique principale.
  Sur un taux de positifs de 0,1 %, il reste flatteur même pour un modèle
  inutilisable en production.
- PR-AUC est la métrique de référence.
- precision@k répond à la seule question que pose un auditeur : sur les k
  alertes que je peux traiter aujourd'hui, combien sont de vraies fraudes.
- Le seuil de décision se calibre sur la validation, jamais sur le test.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    fbeta_score,
    precision_recall_curve,
    roc_auc_score,
)


@dataclass
class DetectionMetrics:
    """Rapport de performance d'un détecteur sur un jeu de test."""

    pr_auc: float
    roc_auc: float
    f2: float
    precision: float
    recall: float
    threshold: float
    precision_at_100: float
    precision_at_1pct: float
    recall_at_1pct: float
    n_positives: int
    n_samples: int

    def to_dict(self) -> dict:
        return asdict(self)

    def __repr__(self) -> str:  # pragma: no cover - affichage
        return (
            f"PR-AUC={self.pr_auc:.4f} | F2={self.f2:.4f} | "
            f"P@100={self.precision_at_100:.4f} | "
            f"positifs={self.n_positives}/{self.n_samples}"
        )


def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    """Proportion de vraies fraudes parmi les k scores les plus élevés."""
    k = min(k, len(y_score))
    if k == 0:
        return float("nan")
    top = np.argsort(y_score)[::-1][:k]
    return float(np.mean(y_true[top]))


def recall_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    """Part des fraudes totales capturées dans les k premières alertes."""
    k = min(k, len(y_score))
    total = int(np.sum(y_true))
    if total == 0:
        return float("nan")
    top = np.argsort(y_score)[::-1][:k]
    return float(np.sum(y_true[top]) / total)


def best_f2_threshold(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Seuil maximisant le F2 sur le jeu passé en argument.

    À n'appeler que sur la validation. L'appeler sur le test revient à
    optimiser un hyperparamètre sur le test.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    beta2 = 4.0
    denom = beta2 * precision[:-1] + recall[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        f2 = np.where(denom > 0, (1 + beta2) * precision[:-1] * recall[:-1] / denom, 0.0)
    if len(f2) == 0:
        return 0.5
    return float(thresholds[int(np.argmax(f2))])


def evaluate(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float | None = None,
) -> DetectionMetrics:
    """Calcule le rapport complet pour un jeu de prédictions.

    Args:
        y_true: labels binaires.
        y_score: scores continus (probabilité ou score d'anomalie).
        threshold: seuil calibré sur la validation. Si None, un seuil est
            estimé sur place — acceptable pour un diagnostic rapide,
            jamais pour un résultat rapporté.
    """
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)

    if threshold is None:
        threshold = best_f2_threshold(y_true, y_score)

    y_pred = (y_score >= threshold).astype(int)

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0

    k_1pct = max(1, int(0.01 * len(y_score)))

    return DetectionMetrics(
        pr_auc=float(average_precision_score(y_true, y_score)),
        roc_auc=float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else float("nan"),
        f2=float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        precision=precision,
        recall=recall,
        threshold=float(threshold),
        precision_at_100=precision_at_k(y_true, y_score, 100),
        precision_at_1pct=precision_at_k(y_true, y_score, k_1pct),
        recall_at_1pct=recall_at_k(y_true, y_score, k_1pct),
        n_positives=int(np.sum(y_true)),
        n_samples=len(y_true),
    )


def aggregate_seeds(reports: list[DetectionMetrics]) -> dict[str, tuple[float, float]]:
    """Agrège plusieurs exécutions en moyenne et écart-type.

    Aucun résultat du projet n'est rapporté sur une seule seed.
    """
    if not reports:
        return {}
    keys = [k for k, v in reports[0].to_dict().items() if isinstance(v, (int, float))]
    out: dict[str, tuple[float, float]] = {}
    for key in keys:
        values = np.array([r.to_dict()[key] for r in reports], dtype=float)
        out[key] = (float(np.nanmean(values)), float(np.nanstd(values)))
    return out
