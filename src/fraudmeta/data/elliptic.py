"""Chargement d'Elliptic / Elliptic++.

Structure attendue dans data/raw/elliptic/ :
    elliptic_txs_features.csv   (id, pas de temps, 165 features)
    elliptic_txs_classes.csv    (id, classe : 1 illicite, 2 licite, unknown)
    elliptic_txs_edgelist.csv   (txId1, txId2)

Convention du projet : classe 1 -> label 1 (fraude), classe 2 -> 0.
Les transactions "unknown" sont exclues de l'apprentissage supervisé mais
conservées dans le graphe, car elles portent de l'information structurelle.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .base import FraudDataset


def load(root: Path, keep_unknown: bool = False) -> FraudDataset:
    """Charge Elliptic sous forme de FraudDataset."""
    base = Path(root) / "elliptic"
    features = pd.read_csv(base / "elliptic_txs_features.csv", header=None)
    classes = pd.read_csv(base / "elliptic_txs_classes.csv")

    features.columns = ["txId", "time_step"] + [f"f{i}" for i in range(features.shape[1] - 2)]
    df = features.merge(classes, on="txId", how="left")

    label_map = {"1": 1, "2": 0, 1: 1, 2: 0}
    df = df.copy()  # défragmente après le merge, évite le PerformanceWarning
    df["label"] = df["class"].map(label_map)

    if not keep_unknown:
        df = df[df["label"].notna()].reset_index(drop=True)

    y = df["label"].fillna(-1).astype(int).to_numpy()
    timestamps = df["time_step"].to_numpy()
    entity_ids = {"tx": df["txId"].to_numpy()}
    X = df.drop(columns=["txId", "time_step", "class", "label"])

    return FraudDataset(
        name="elliptic",
        X=X,
        y=y,
        timestamps=timestamps,
        entity_ids=entity_ids,
    )


def load_edges(root: Path) -> pd.DataFrame:
    """Liste d'arêtes du graphe de transactions."""
    return pd.read_csv(Path(root) / "elliptic" / "elliptic_txs_edgelist.csv")
