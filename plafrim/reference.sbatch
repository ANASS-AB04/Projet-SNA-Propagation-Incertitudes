#!/bin/bash
# Monte Carlo de référence (2^20 tirages par cas) et étude de convergence, sur un nœud entier.
#   sbatch plafrim/reference.sbatch                            # les deux cas (≈ 20 min par cas sur 8 cœurs)
#   sbatch plafrim/reference.sbatch source                     # un seul cas
#   sbatch plafrim/reference.sbatch source --N 101 --sans-convergence   # autre maillage (options de main_reference.py)
#   sbatch -C "sirocco&a100" plafrim/reference.sbatch          # PlaFRIM principal : sur un A100
# À lancer depuis la racine du projet. Journal : plafrim/<nom>-<tâche>.out
#SBATCH --job-name=sna-reference
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=plafrim/%x-%j.out
set -euo pipefail

CAS=${1:-les_deux}
shift || true

source "$SLURM_SUBMIT_DIR/plafrim/env.sh"
python main_reference.py --cas "$CAS" "$@"
