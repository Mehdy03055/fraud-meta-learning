# Dynamic Meta-Learning Framework for Explainable Financial Anomaly Detection

Projet de recherche 2026–2027 — ESILV / De Vinci Research Center.

Détection d'anomalies financières combinant meta-learning explicable, gestion
du concept drift et modélisation relationnelle par graphes.

## Règles méthodologiques

Ces quatre règles sont fixées au Mois 1 et ne se renégocient pas en cours de
projet. Elles existent parce que chacune correspond à une erreur qui ne fait
pas planter le code : elle améliore silencieusement les résultats.

1. **Aucun split aléatoire.** Tout découpage passe par `fraudmeta.evaluation.splits`.
   Un split aléatoire sur des données soumises au drift mélange passé et futur
   et gonfle les scores de dix à vingt points.
2. **Le seuil de décision se calibre sur la validation.** L'optimiser sur le
   test revient à ajuster un hyperparamètre sur le test.
3. **Aucun résultat rapporté sur une seule seed.** Cinq seeds, moyenne et
   écart-type, liste figée dans `fraudmeta.utils.SEEDS`.
4. **PR-AUC est la métrique principale.** ROC-AUC est calculé et rapporté mais
   ne sert jamais à conclure : sur un taux de positifs de 0,1 % il reste
   flatteur pour un modèle inutilisable.

## Installation

```bash
git clone <url-du-repo>
cd fraud-meta-learning
python -m venv .venv && source .venv/bin/activate
make install
make test
```

Les extras s'installent à la demande, par axe de travail :

```bash
pip install -e ".[drift]"   # river
pip install -e ".[graph]"   # torch, torch-geometric
pip install -e ".[xai]"     # shap, lime
```

## Données

Rien n'est versionné dans `data/`. Volume d'une part, licence et RGPD de
l'autre : un commit de données partenaire est irréversible.

| Jeu | Emplacement | Pourquoi |
|---|---|---|
| Elliptic++ | `data/raw/elliptic/` | 49 pas de temps, drift documenté, graphe natif. Le seul jeu public couvrant les deux axes du projet. |
| IEEE-CIS | `data/raw/ieee_cis/` | Identifiants de cartes, dispositifs et adresses : graphe constructible par jointure, plus proche d'un cas d'audit. |

Le jeu `creditcard.csv` de l'ULB est écarté : features anonymisées par PCA,
aucun identifiant d'entité, deux jours d'historique. Incompatible avec les
deux contributions centrales.

## Utilisation

```python
from fraudmeta.data import load_dataset
from fraudmeta.evaluation import temporal_split, evaluate, best_f2_threshold
from fraudmeta.models import build_baseline

ds = load_dataset("elliptic")
split = temporal_split(ds.timestamps, train_frac=0.6, val_frac=0.2)

model = build_baseline("xgboost", seed=0)
model.fit(ds.X.iloc[split.train], ds.y[split.train])

val_scores = model.predict_proba(ds.X.iloc[split.val])[:, 1]
threshold = best_f2_threshold(ds.y[split.val], val_scores)

test_scores = model.predict_proba(ds.X.iloc[split.test])[:, 1]
print(evaluate(ds.y[split.test], test_scores, threshold=threshold))
```

Comparaison des trois stratégies de mise à jour en contexte évolutif :

```python
from fraudmeta.drift import ADWIN
from fraudmeta.evaluation import compare_strategies
from fraudmeta.models import build_baseline

results = compare_strategies(
    ds.X.to_numpy(), ds.y, ds.timestamps,
    model_factory=lambda: build_baseline("xgboost"),
    detector_factory=lambda: ADWIN(delta=0.002),
    n_batches=20,
)
for name, r in results.items():
    print(r)
```

La stratégie `periodic` — réentraîner tous les *n* lots sans aucune détection —
est la baseline qui invalide la moitié de la littérature sur le drift. Si la
détection ne la bat pas, il faut le savoir au Mois 3.

## Structure

```
src/fraudmeta/
├── data/           chargeurs, contrat FraudDataset (features, labels, axe temporel)
├── evaluation/     splits temporels, métriques, boucle prequential
├── models/         baselines figées
├── drift/          détecteurs (ADWIN, Page-Hinkley, contrôle nul)
└── utils/          graines
configs/            protocole d'évaluation figé
scripts/            points d'entrée exécutables
tests/              garde-fous anti-fuite temporelle
```

## Feuille de route

| Mois | Objet |
|---|---|
| 1 | Cadrage, environnement, protocole d'évaluation, baselines, revue de littérature |
| 2 | Reproduction du modèle de meta-learning existant |
| 3 | Intégration de la détection de concept drift |
| 4 | Construction du graphe financier et modèles GNN |
| 5 | Intégration dans le méta-modèle, explicabilité avancée |
| 6 | Évaluation finale, rapport et article |

## Points ouverts

- Délai réel de confirmation des labels côté partenaire. Conditionne le
  paramètre `label_delay` de la boucle prequential, et donc la validité
  opérationnelle de tout l'axe drift.
- Identifiants d'entités disponibles dans les données partenaire. Sans eux,
  l'axe graphe n'est pas réalisable sur données réelles.
- Code et splits du travail de référence, nécessaires à la reproduction du
  Mois 2.
