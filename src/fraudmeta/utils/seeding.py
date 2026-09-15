"""Graines fixes.

Aucun résultat du projet n'est rapporté sur une seule seed. Cette liste est
la liste officielle : elle ne change pas en cours de projet, sous peine de
rendre les comparaisons entre expériences invalides.
"""

from __future__ import annotations

import os
import random

import numpy as np

SEEDS = [0, 1, 2, 3, 4]


def set_seed(seed: int) -> None:
    """Fixe les graines de tous les générateurs utilisés."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
