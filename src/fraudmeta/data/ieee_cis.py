"""Chargement d'IEEE-CIS Fraud Detection.

Structure attendue dans data/raw/ieee_cis/ :
    train_transaction.csv
    train_identity.csv

Intérêt principal pour ce projet : les colonnes card1..card6, addr1, addr2,
P_emaildomain et DeviceInfo fournissent des identifiants d'entités réels,
donc un graphe constructible par jointure. TransactionDT donne un axe
temporel continu en secondes depuis une origine arbitraire.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .base import FraudDataset

ENTITY_COLUMNS = ["card1", "card2", "addr1", "P_emaildomain", "DeviceInfo"]


def load(root: Path, n_rows: int | None = None, n_periods: int = 30) -> FraudDataset:
    """Charge IEEE-CIS sous forme de FraudDataset.

    Args:
        n_rows: limite de lignes, utile pour itérer vite en développement.
        n_periods: nombre de tranches temporelles discrètes construites à
            partir de TransactionDT. Le drift s'étudie sur ces tranches.
    """
    base = Path(root) / "ieee_cis"
    tx = pd.read_csv(base / "train_transaction.csv", nrows=n_rows)

    identity_path = base / "train_identity.csv"
    if identity_path.exists():
        identity = pd.read_csv(identity_path)
        tx = tx.merge(identity, on="TransactionID", how="left")

    tx = tx.sort_values("TransactionDT").reset_index(drop=True)

    y = tx["isFraud"].astype(int).to_numpy()
    timestamps = pd.qcut(tx["TransactionDT"], q=n_periods, labels=False, duplicates="drop").to_numpy()

    entity_ids = {
        col: tx[col].astype(str).to_numpy()
        for col in ENTITY_COLUMNS
        if col in tx.columns
    }

    drop = ["isFraud", "TransactionID", "TransactionDT"]
    X = tx.drop(columns=[c for c in drop if c in tx.columns])

    # Encodage minimal : les catégorielles passent en codes entiers.
    # À remplacer par un encodage réfléchi une fois l'EDA faite.
    for col in X.select_dtypes(include=["object"]).columns:
        X[col] = X[col].astype("category").cat.codes

    return FraudDataset(
        name="ieee_cis",
        X=X,
        y=y,
        timestamps=timestamps,
        entity_ids=entity_ids,
    )
