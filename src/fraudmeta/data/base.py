"""Contrat commun à tous les jeux de données du projet.

Tout jeu de données utilisable ici expose trois choses obligatoires :
une matrice de features, des labels, et un axe temporel. Un jeu sans axe
temporel ne permet ni split honnête ni étude du drift, et n'a donc pas sa
place dans ce projet — c'est la raison pour laquelle creditcard.csv (ULB)
est écarté.

Les identifiants d'entités sont optionnels au niveau du contrat mais
indispensables pour l'axe graphe : un jeu qui n'en expose aucun ne permet
pas de construire le graphe financier.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

DATA_ROOT = Path(__file__).resolve().parents[3] / "data"


@dataclass
class FraudDataset:
    """Jeu de données de détection de fraude avec axe temporel."""

    name: str
    X: pd.DataFrame
    y: np.ndarray
    timestamps: np.ndarray
    entity_ids: dict[str, np.ndarray] = field(default_factory=dict)
    feature_names: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if len(self.X) != len(self.y) or len(self.X) != len(self.timestamps):
            raise ValueError("X, y et timestamps doivent avoir la même longueur.")
        if not self.feature_names:
            self.feature_names = list(self.X.columns)

    @property
    def positive_rate(self) -> float:
        return float(np.mean(self.y))

    @property
    def n_periods(self) -> int:
        return int(len(np.unique(self.timestamps)))

    @property
    def supports_graph(self) -> bool:
        """Vrai si au moins un identifiant d'entité permet de relier des lignes."""
        return len(self.entity_ids) > 0

    def summary(self) -> dict:
        return {
            "name": self.name,
            "n_samples": len(self.y),
            "n_features": self.X.shape[1],
            "positive_rate": round(self.positive_rate, 6),
            "n_positives": int(np.sum(self.y)),
            "n_periods": self.n_periods,
            "entity_types": list(self.entity_ids),
            "supports_graph": self.supports_graph,
        }

    def __repr__(self) -> str:  # pragma: no cover - affichage
        s = self.summary()
        return (
            f"FraudDataset({s['name']}, n={s['n_samples']}, "
            f"features={s['n_features']}, positifs={s['positive_rate']:.4%}, "
            f"périodes={s['n_periods']}, graphe={s['supports_graph']})"
        )


_REGISTRY: dict[str, str] = {
    "elliptic": "fraudmeta.data.elliptic:load",
    "ieee_cis": "fraudmeta.data.ieee_cis:load",
}


def load_dataset(name: str, root: Path | None = None, **kwargs) -> FraudDataset:
    """Charge un jeu de données par son nom court."""
    if name not in _REGISTRY:
        raise KeyError(f"Jeu inconnu : {name}. Disponibles : {sorted(_REGISTRY)}")
    module_path, func_name = _REGISTRY[name].split(":")
    import importlib

    module = importlib.import_module(module_path)
    return getattr(module, func_name)(root=root or DATA_ROOT / "raw", **kwargs)
