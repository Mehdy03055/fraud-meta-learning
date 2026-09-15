#!/usr/bin/env bash
# Téléchargement des jeux de données publics du projet.
#
# Les données ne sont jamais versionnées : volume, licence, et surtout le
# précédent que ça créerait pour les données partenaire. Ce script est
# versionné, son résultat ne l'est pas.
#
# Prérequis :
#   pip install kaggle
#   kaggle auth login          # OAuth via navigateur, recommandé
#
#   Alternatives sans OAuth : ~/.kaggle/access_token, ~/.kaggle/kaggle.json,
#   ou la variable d'environnement KAGGLE_API_TOKEN.
#
# Pour IEEE-CIS, il faut avoir accepté les règles de la compétition sur le
# site une fois, sinon l'API renvoie un 403.
#
# Usage :
#   bash scripts/download_data.sh            # tout
#   bash scripts/download_data.sh elliptic   # un seul jeu

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW="$ROOT/data/raw"
TARGET="${1:-all}"

log() { printf '\033[0;36m==>\033[0m %s\n' "$1"; }
warn() { printf '\033[0;33m!  \033[0m%s\n' "$1"; }
fail() { printf '\033[0;31mx  \033[0m%s\n' "$1" >&2; exit 1; }

command -v kaggle >/dev/null 2>&1 || fail "kaggle introuvable. Installer avec: pip install kaggle"

# On ne devine pas le mécanisme d'authentification (OAuth, access_token,
# kaggle.json, variable d'environnement) : on teste un vrai appel API.
if ! kaggle competitions list >/dev/null 2>&1; then
  fail "Authentification Kaggle absente ou invalide. Lancer: kaggle auth login"
fi

download_elliptic() {
  local dir="$RAW/elliptic"
  if [ -f "$dir/elliptic_txs_features.csv" ]; then
    log "Elliptic déjà présent, téléchargement ignoré."
    return
  fi
  log "Téléchargement d'Elliptic (~400 Mo)"
  mkdir -p "$dir"
  kaggle datasets download -d ellipticco/elliptic-data-set -p "$dir" --unzip

  # L'archive crée parfois un sous-dossier : on remonte les CSV.
  find "$dir" -mindepth 2 -name '*.csv' -exec mv -n {} "$dir/" \; 2>/dev/null || true
  find "$dir" -mindepth 1 -type d -empty -delete 2>/dev/null || true

  for f in elliptic_txs_features.csv elliptic_txs_classes.csv elliptic_txs_edgelist.csv; do
    [ -f "$dir/$f" ] || warn "Fichier attendu manquant : $f"
  done
}

download_ieee_cis() {
  local dir="$RAW/ieee_cis"
  if [ -f "$dir/train_transaction.csv" ]; then
    log "IEEE-CIS déjà présent, téléchargement ignoré."
    return
  fi
  log "Téléchargement d'IEEE-CIS (~1,2 Go)"
  mkdir -p "$dir"
  if ! kaggle competitions download -c ieee-fraud-detection -p "$dir"; then
    warn "Échec. Accepter les règles sur kaggle.com/c/ieee-fraud-detection puis relancer."
    return 1
  fi
  unzip -qo "$dir"/*.zip -d "$dir" && rm -f "$dir"/*.zip
}

case "$TARGET" in
  elliptic) download_elliptic ;;
  ieee_cis) download_ieee_cis ;;
  all)      download_elliptic; download_ieee_cis ;;
  *)        fail "Cible inconnue : $TARGET (elliptic | ieee_cis | all)" ;;
esac

log "Contenu de data/raw :"
du -sh "$RAW"/* 2>/dev/null || true

log "Vérification des chargeurs"
cd "$ROOT"
PYTHONPATH=src python - <<'PY'
from fraudmeta.data import load_dataset
for name in ["elliptic", "ieee_cis"]:
    try:
        ds = load_dataset(name, **({"n_rows": 50000} if name == "ieee_cis" else {}))
        print(f"  {name}: OK  {ds.summary()}")
    except FileNotFoundError:
        print(f"  {name}: non téléchargé")
    except Exception as exc:
        print(f"  {name}: erreur -> {type(exc).__name__}: {exc}")
PY
