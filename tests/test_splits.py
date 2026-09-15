"""Tests des garde-fous temporels.

Ces tests existent pour une raison : une fuite temporelle est silencieuse.
Elle ne fait pas planter le code, elle améliore les scores.
"""

import numpy as np
import pytest

from fraudmeta.evaluation import (
    assert_no_temporal_leakage,
    prequential_batches,
    temporal_split,
)


def test_temporal_split_is_ordered():
    ts = np.arange(100)
    split = temporal_split(ts, train_frac=0.6, val_frac=0.2)
    assert ts[split.train].max() < ts[split.val].min()
    assert ts[split.val].max() < ts[split.test].min()


def test_temporal_split_handles_unsorted_input():
    rng = np.random.default_rng(0)
    ts = rng.permutation(100)
    split = temporal_split(ts)
    assert ts[split.train].max() < ts[split.test].min()


def test_leakage_guard_catches_random_split():
    ts = np.arange(100)
    rng = np.random.default_rng(0)
    idx = rng.permutation(100)
    with pytest.raises(AssertionError):
        assert_no_temporal_leakage(ts, idx[:60], idx[60:])


def test_prequential_history_never_contains_future():
    ts = np.arange(200)
    for history, batch in prequential_batches(ts, n_batches=10):
        assert ts[history].max() < ts[batch].min()
