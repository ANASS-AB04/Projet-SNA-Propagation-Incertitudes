#!/bin/bash
# Coûts hors ligne et en ligne (main_vitesses.py) sur un nœud entier, seul sur sa machine (mesures de temps) :
# N = 50 à 1631, complet exact et BDF, Galerkin sur la variété, volumes finis par nuage, entraînement.
#   sbatch plafrim/vitesses.sbatch                     # les deux cas
#   sbatch plafrim/vitesses.sbatch source --maillages 50 101 203
# Prérequis : resultats/modes_<cas>.npz (main_modes.py), reference_<cas>.npz et variete_<cas>_complete_r<r>.pkl
# (N = 50). À lancer depuis la racine du projet. Journal : plafrim/<nom>-<tâche>.out
#SBATCH --job-name=sna-vitesses
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=plafrim/%x-%j.out
set -euo pipefail

CAS=${1:-les_deux}
shift || true

source "$SLURM_SUBMIT_DIR/plafrim/env.sh"
python main_vitesses.py --cas "$CAS" "$@"
