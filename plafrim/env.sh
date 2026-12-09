# Environnement commun aux scripts de plafrim/ (à sourcer) : racine du projet et venv Python.
#   cluster de formation (CPU) : venv dans le projet, RACINE/.venv     (bash plafrim/installer.sh cpu)
#   PlaFRIM principal (GPU)    : venv dans /beegfs/$USER/venv_sna      (bash plafrim/installer.sh gpu)
# Une variable VENV définie avant l'appel l'emporte.
RACINE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
if [ -z "${VENV:-}" ]; then
    if [ -d "$RACINE/.venv" ]; then VENV=$RACINE/.venv; else VENV=/beegfs/$USER/venv_sna; fi
fi
if [ ! -f "$VENV/bin/activate" ]; then
    echo "venv introuvable ($VENV) : lancer d'abord bash plafrim/installer.sh cpu|gpu" >&2
    exit 1
fi
source "$VENV/bin/activate"
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
cd "$RACINE"
echo "== $(hostname) : $(nproc) cœurs, $(python --version), venv $VENV"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null | sed 's/^/   GPU : /'
fi
