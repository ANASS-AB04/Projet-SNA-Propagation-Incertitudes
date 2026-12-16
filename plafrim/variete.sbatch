#!/bin/bash
# Variété conditionnée par le matériau et Galerkin sur la variété (main_variete.py), un cas par tâche : les trois
# décodeurs (pertes l2, energie, complete) sont entraînés en parallèle, chacun sur un tiers du nœud, puis évalués
# ensemble (erreurs de test, borne a posteriori, Liouville contre la référence).
#   sbatch plafrim/variete.sbatch conductivite
#   sbatch plafrim/variete.sbatch source --adam 40000             # options de main_variete.py, sauf --pertes
# À lancer depuis la racine du projet. Journaux : plafrim/<nom>-<tâche>.out, et <nom>-<tâche>-<perte>.out pour
# chaque entraînement.
#SBATCH --job-name=sna-variete
#SBATCH --exclusive
#SBATCH --time=03:00:00
#SBATCH --output=plafrim/%x-%j.out
set -euo pipefail

CAS=${1:?usage : sbatch plafrim/variete.sbatch conductivite|source [options de main_variete.py]}
shift

source "$SLURM_SUBMIT_DIR/plafrim/env.sh"
for f in monte_carlo reference; do                  # POD (main.py) et référence à 2^20 tirages (main_reference.py)
    [ -f "resultats/${f}_$CAS.npz" ] || { echo "resultats/${f}_$CAS.npz absent : le copier (plafrim/README.md)" >&2; exit 1; }
done

n=$(( $(nproc) / 3 ))
pids=()
i=0
for perte in l2 energie complete; do
    taskset -c $(( i * n ))-$(( i * n + n - 1 )) \
        python main_variete.py --cas "$CAS" "$@" --pertes $perte --entrainer-seulement \
        > "plafrim/$SLURM_JOB_NAME-$SLURM_JOB_ID-$perte.out" 2>&1 &
    pids+=($!)
    i=$(( i + 1 ))
done
for pid in "${pids[@]}"; do wait "$pid"; done      # un entraînement en échec arrête la tâche (set -e)
echo "== entraînements terminés : $(date)"
python main_variete.py --cas "$CAS" "$@"           # charge les trois décodeurs et évalue
