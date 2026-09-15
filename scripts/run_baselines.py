#!/usr/bin/env python
"""Exécute les baselines sur un split temporel, cinq seeds.

Usage:
    python scripts/run_baselines.py --dataset elliptic
    python scripts/run_baselines.py --dataset ieee_cis --n-rows 100000
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from fraudmeta.data import load_dataset
from fraudmeta.evaluation import (
    aggregate_seeds,
    assert_no_temporal_leakage,
    best_f2_threshold,
    evaluate,
    temporal_split,
)
from fraudmeta.models import BASELINES, build_baseline
from fraudmeta.utils import SEEDS, set_seed

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["elliptic", "ieee_cis"])
    parser.add_argument("--models", nargs="+", default=list(BASELINES))
    parser.add_argument("--n-rows", type=int, default=None)
    args = parser.parse_args()

    kwargs = {"n_rows": args.n_rows} if args.dataset == "ieee_cis" else {}
    ds = load_dataset(args.dataset, **kwargs)
    print(ds)

    split = temporal_split(ds.timestamps, train_frac=0.6, val_frac=0.2)
    assert_no_temporal_leakage(ds.timestamps, split.train, split.test)
    print(split)

    X = ds.X.to_numpy(dtype=float, na_value=0.0)
    y = ds.y

    rows = []
    for model_name in args.models:
        reports = []
        for seed in SEEDS:
            set_seed(seed)
            model = build_baseline(model_name, seed=seed)
            model.fit(X[split.train], y[split.train])

            # Seuil calibré sur validation uniquement.
            val_scores = model.predict_proba(X[split.val])[:, 1]
            threshold = best_f2_threshold(y[split.val], val_scores)

            test_scores = model.predict_proba(X[split.test])[:, 1]
            reports.append(evaluate(y[split.test], test_scores, threshold=threshold))

        agg = aggregate_seeds(reports)
        print(f"\n{model_name}")
        for key in ["pr_auc", "f2", "precision_at_100", "roc_auc"]:
            mean, std = agg[key]
            print(f"  {key:<18} {mean:.4f} ± {std:.4f}")

        rows.append({"model": model_name, **{
            f"{k}_{s}": v[i] for k, v in agg.items() for i, s in enumerate(["mean", "std"])
        }})

    RESULTS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = RESULTS / f"baselines_{args.dataset}_{stamp}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nRésultats écrits dans {out}")


if __name__ == "__main__":
    main()
