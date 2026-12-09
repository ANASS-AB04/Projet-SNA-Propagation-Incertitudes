#!/bin/bash
# Entraînement des PINN d'un cas (transitoire puis stationnaire, réglages complets), sur un nœud entier.
#   sbatch plafrim/pinn.sbatch conductivite                              # les deux problèmes
#   sbatch plafrim/pinn.sbatch source transitoire                        # un seul problème (tâches en parallèle)
#   sbatch plafrim/pinn.sbatch source stationnaire --adam 10000          # options de main_pinn.py après le problème
#   sbatch -C "sirocco&a100" plafrim/pinn.sbatch conductivite            # PlaFRIM principal : sur un A100
# À lancer depuis la racine du projet. Journal : plafrim/<nom>-<tâche>.out
#SBATCH --job-name=sna-pinn
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=plafrim/%x-%j.out
set -euo pipefail

CAS=${1:?usage : sbatch plafrim/pinn.sbatch conductivite|source [transitoire|stationnaire|les_deux] [options]}
PROBLEME=${2:-les_deux}
shift $(( $# < 2 ? $# : 2 ))

source "$SLURM_SUBMIT_DIR/plafrim/env.sh"
python main_pinn.py --cas "$CAS" --probleme "$PROBLEME" "$@"
