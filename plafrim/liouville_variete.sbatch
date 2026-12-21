#!/bin/bash
# Liouville en volumes finis sur la variété conditionnée (main_liouville_variete.py), un cas et un maillage par tâche,
# sur un nœud entier : grille de matériaux latents k^3 (défaut 1000 nuages), volumes finis 200 x 80, boîte commune et
# boîte par nuage, puis (options) l'étude de quadrature et la convergence des volumes finis.
#   sbatch plafrim/liouville_variete.sbatch conductivite --quadrature --convergence          # N = 50, tout
#   sbatch plafrim/liouville_variete.sbatch source --N 101                                   # autre maillage
#   sbatch --dependency=afterok:<références>:<décodeurs> plafrim/liouville_variete.sbatch conductivite --N 74
# Prérequis du maillage N : resultats/monte_carlo_<cas>_N<N>.npz (main.py), reference_<cas>_N<N>.npz
# (reference.sbatch), variete_<cas>_complete_r<r>_N<N>.pkl (decodeurs.sbatch) et modes_<cas>.npz (main_modes.py).
# À lancer depuis la racine du projet. Journal : plafrim/<nom>-<tâche>.out
#SBATCH --job-name=sna-liouville-variete
#SBATCH --exclusive
#SBATCH --time=06:00:00
#SBATCH --output=plafrim/%x-%j.out
set -euo pipefail
[ $# -ge 1 ] || { echo "usage : sbatch plafrim/liouville_variete.sbatch <cas> [options de main_liouville_variete.py]" >&2; exit 1; }

CAS=$1
shift

source "$SLURM_SUBMIT_DIR/plafrim/env.sh"
python main_liouville_variete.py --cas "$CAS" "$@"
