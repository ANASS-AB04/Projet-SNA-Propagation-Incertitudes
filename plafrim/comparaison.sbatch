#!/bin/bash
# Comparaison POD / PINN sur les 2^20 tirages de la référence (après reference.sbatch et pinn.sbatch).
#   sbatch plafrim/comparaison.sbatch conductivite
#   sbatch plafrim/comparaison.sbatch source --n 16                     # 2^16 premiers tirages seulement
#   sbatch -C "sirocco&a100" plafrim/comparaison.sbatch conductivite    # PlaFRIM principal : sur un A100
# À lancer depuis la racine du projet. Journal : plafrim/<nom>-<tâche>.out
#SBATCH --job-name=sna-comparaison
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --output=plafrim/%x-%j.out
set -euo pipefail

CAS=${1:?usage : sbatch plafrim/comparaison.sbatch conductivite|source [options de main_comparaison.py]}
shift

source "$SLURM_SUBMIT_DIR/plafrim/env.sh"
[ -f "resultats/monte_carlo_$CAS.npz" ] || python main.py                 # trajectoires d'apprentissage de la POD
python main_comparaison.py --cas "$CAS" --methode les_deux "$@"
