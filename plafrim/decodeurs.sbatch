#!/bin/bash
# Décodeurs conditionnés à r modes de correction (main_variete.py --modes r, perte complète) : jusqu'à trois
# entraînements en parallèle sur un nœud (un tiers chacun), puis l'évaluation de chacun, si la référence à 2^20 tirages
# de son maillage existe (sinon : à relancer après main_reference.py --N ...).
#   sbatch plafrim/decodeurs.sbatch "conductivite 50 14" "conductivite 74 19" "conductivite 101 23"
#   sbatch plafrim/decodeurs.sbatch "source 50 2" "source 74 2" "source 101 2"
#   sbatch --dependency=afterok:<tâche> plafrim/decodeurs.sbatch ...         # après les références
# Chaque argument : cas, N, r (r donné par main_modes.py). Journaux : plafrim/<nom>-<tâche>.out et
# plafrim/<nom>-<tâche>-<cas>-N<N>-r<r>.out pour chaque entraînement et chaque évaluation.
#SBATCH --job-name=sna-decodeurs
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --output=plafrim/%x-%j.out
set -euo pipefail
[ $# -ge 1 ] && [ $# -le 3 ] || { echo "usage : sbatch plafrim/decodeurs.sbatch \"cas N r\" ... (1 à 3)" >&2; exit 1; }

source "$SLURM_SUBMIT_DIR/plafrim/env.sh"
suffixe() { [ "$1" = 50 ] && echo "" || echo "_N$1"; }
for spec in "$@"; do
    read -r CAS N R <<< "$spec"
    f="resultats/monte_carlo_$CAS$(suffixe "$N").npz"
    [ -f "$f" ] || { echo "$f absent : python main.py --N $N, puis le copier (plafrim/README.md)" >&2; exit 1; }
done

n=$(( $(nproc) / 3 ))
lancer() {                                          # lancer <étape> <options de main_variete.py> : un tiers de nœud
    local i=0 pids=() etape=$1
    shift
    for spec in "${SPECS[@]}"; do
        read -r CAS N R <<< "$spec"
        if [ "$etape" = evaluation ] && [ ! -f "resultats/reference_$CAS$(suffixe "$N").npz" ]; then
            echo "== resultats/reference_$CAS$(suffixe "$N").npz absent : évaluation de $CAS N = $N r = $R à relancer"
            continue
        fi
        taskset -c $(( i * n ))-$(( i * n + n - 1 )) \
            python main_variete.py --cas "$CAS" --N "$N" --modes "$R" --pertes complete "$@" \
            >> "plafrim/$SLURM_JOB_NAME-$SLURM_JOB_ID-$CAS-N$N-r$R.out" 2>&1 &
        pids+=($!)
        i=$(( i + 1 ))
    done
    for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid"; done    # un échec arrête la tâche (set -e)
}
SPECS=("$@")
lancer entrainement --entrainer-seulement
echo "== entraînements terminés : $(date)"
lancer evaluation
echo "== évaluations terminées : $(date)"
