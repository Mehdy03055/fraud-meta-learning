"""Découpages temporels.

Règle non négociable du projet : aucun split aléatoire.
En présence de concept drift, un split aléatoire mélange passé et futur et
produit une fuite qui gonfle artificiellement les scores. Tout découpage
passe par ce module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Sequence

import numpy as np


@dataclass(frozen=True)
class Split:
    """Indices d'un découpage train / validation / test."""

    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def __repr__(self) -> str:  # pragma: no cover - affichage
        return (
            f"Split(train={len(self.train)}, "
            f"val={len(self.val)}, test={len(self.test)})"
        )


def temporal_split(
    timestamps: Sequence,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
) -> Split:
    """Découpe une série en trois blocs contigus ordonnés dans le temps.

    Le bloc de validation sert à calibrer les seuils de décision. Il est
    placé *entre* train et test, jamais après : calibrer un seuil sur des
    données postérieures au test est une fuite.

    Args:
        timestamps: valeur temporelle de chaque observation (pas de temps,
            date, ou tout élément ordonnable).
        train_frac: proportion d'observations en apprentissage.
        val_frac: proportion d'observations en validation.

    Returns:
        Split contenant les indices de chaque bloc.
    """
    if not 0 < train_frac < 1 or not 0 <= val_frac < 1:
        raise ValueError("train_frac et val_frac doivent être dans [0, 1[.")
    if train_frac + val_frac >= 1:
        raise ValueError("train_frac + val_frac doit laisser de la place au test.")

    ts = np.asarray(timestamps)
    order = np.argsort(ts, kind="stable")
    n = len(order)

    n_train = int(n * train_frac)
    n_val = int(n * val_frac)

    return Split(
        train=order[:n_train],
        val=order[n_train : n_train + n_val],
        test=order[n_train + n_val :],
    )


def temporal_split_by_period(
    timestamps: Sequence,
    train_until,
    val_until,
) -> Split:
    """Découpe par bornes temporelles explicites plutôt que par proportions.

    À privilégier dès qu'on dispose de pas de temps interprétables
    (Elliptic++ en compte 49) : les bornes deviennent reproductibles et
    comparables entre expériences.
    """
    ts = np.asarray(timestamps)
    train = np.where(ts <= train_until)[0]
    val = np.where((ts > train_until) & (ts <= val_until))[0]
    test = np.where(ts > val_until)[0]

    if len(train) == 0 or len(test) == 0:
        raise ValueError("Bornes temporelles vides : vérifier train_until/val_until.")

    return Split(train=train, val=val, test=test)


def expanding_window(
    timestamps: Sequence,
    n_folds: int = 5,
    min_train_frac: float = 0.4,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Validation croisée à fenêtre croissante (train s'allonge, test glisse).

    C'est l'équivalent honnête de la k-fold pour des données temporelles.
    Yield des paires (indices_train, indices_test).
    """
    ts = np.asarray(timestamps)
    order = np.argsort(ts, kind="stable")
    n = len(order)

    start = int(n * min_train_frac)
    step = (n - start) // n_folds

    if step <= 0:
        raise ValueError("Trop de folds pour la taille du jeu de données.")

    for k in range(n_folds):
        train_end = start + k * step
        test_end = train_end + step if k < n_folds - 1 else n
        yield order[:train_end], order[train_end:test_end]


def prequential_batches(
    timestamps: Sequence,
    n_batches: int = 20,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Découpage test-then-train par lots temporels.

    Protocole de référence pour l'évaluation en contexte évolutif : on
    prédit sur le lot suivant, on mesure, puis seulement on l'ajoute à
    l'historique d'apprentissage.

    Yield des paires (historique_disponible, lot_a_predire).
    """
    ts = np.asarray(timestamps)
    order = np.argsort(ts, kind="stable")
    n = len(order)
    size = n // n_batches

    if size == 0:
        raise ValueError("Trop de lots pour la taille du jeu de données.")

    for k in range(1, n_batches):
        history = order[: k * size]
        batch = order[k * size : (k + 1) * size] if k < n_batches - 1 else order[k * size :]
        if len(batch) == 0:
            continue
        yield history, batch


def assert_no_temporal_leakage(
    timestamps: Sequence,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> None:
    """Garde-fou à appeler dans chaque expérience.

    Lève une erreur si la moindre observation d'apprentissage est
    postérieure à la première observation de test.
    """
    ts = np.asarray(timestamps)
    if len(train_idx) == 0 or len(test_idx) == 0:
        return
    if ts[train_idx].max() > ts[test_idx].min():
        raise AssertionError(
            "Fuite temporelle : des données d'apprentissage sont postérieures "
            "au début du test."
        )
