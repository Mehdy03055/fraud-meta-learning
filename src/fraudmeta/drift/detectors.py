"""Détecteurs de concept drift, implémentés sans dépendance externe.

Ces implémentations sont volontairement minimales et lisibles : elles
servent de référence de contrôle. Pour les expériences finales, comparer
avec river (river.drift) et documenter tout écart.

Rappel du garde-fou méthodologique : ces détecteurs sont supervisés, ils
consomment un signal d'erreur. En fraude, ce signal n'est disponible
qu'après confirmation des labels. Le paramètre label_delay de la boucle
prequential existe précisément pour ne pas escamoter ce point.
"""

from __future__ import annotations

import math
from collections import deque


class NoDrift:
    """Détecteur nul. Sert de contrôle : ne signale jamais rien."""

    def update(self, value: float) -> bool:
        return False

    def reset(self) -> None:
        return None


class PageHinkley:
    """Test de Page-Hinkley sur la moyenne d'un signal d'erreur.

    Args:
        delta: tolérance de variation considérée comme normale.
        threshold: seuil de déclenchement (lambda).
        alpha: facteur d'oubli sur la moyenne courante.
    """

    def __init__(self, delta: float = 0.005, threshold: float = 50.0, alpha: float = 0.9999):
        self.delta = delta
        self.threshold = threshold
        self.alpha = alpha
        self.reset()

    def reset(self) -> None:
        self._n = 0
        self._mean = 0.0
        self._sum = 0.0

    def update(self, value: float) -> bool:
        self._n += 1
        self._mean += (value - self._mean) / self._n
        self._sum = max(0.0, self.alpha * self._sum + (value - self._mean - self.delta))
        return self._sum > self.threshold


class ADWIN:
    """Fenêtre adaptative simplifiée (Bifet & Gavaldà).

    Maintient une fenêtre de valeurs et la coupe dès qu'un point de rupture
    sépare deux sous-fenêtres dont les moyennes diffèrent au-delà d'un seuil
    dérivé de la borne de Hoeffding.

    Implémentation pédagogique en O(n) par mise à jour. Suffisante pour des
    signaux agrégés par lot, à remplacer par river.drift.ADWIN pour un flux
    transaction par transaction.
    """

    def __init__(self, delta: float = 0.002, min_window: int = 5, max_window: int = 200):
        self.delta = delta
        self.min_window = min_window
        self.max_window = max_window
        self.reset()

    def reset(self) -> None:
        self._window: deque[float] = deque(maxlen=self.max_window)

    def _cut_threshold(self, n0: int, n1: int) -> float:
        m = 1.0 / (1.0 / n0 + 1.0 / n1)
        delta_prime = self.delta / max(1, len(self._window))
        return math.sqrt((1.0 / (2.0 * m)) * math.log(4.0 / delta_prime))

    def update(self, value: float) -> bool:
        self._window.append(float(value))
        n = len(self._window)
        if n < 2 * self.min_window:
            return False

        values = list(self._window)
        for cut in range(self.min_window, n - self.min_window + 1):
            left, right = values[:cut], values[cut:]
            mean_left = sum(left) / len(left)
            mean_right = sum(right) / len(right)
            if abs(mean_left - mean_right) > self._cut_threshold(len(left), len(right)):
                # Drift détecté : on ne conserve que la partie récente.
                self._window = deque(right, maxlen=self.max_window)
                return True
        return False
