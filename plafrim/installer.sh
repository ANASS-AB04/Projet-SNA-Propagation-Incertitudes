#!/bin/bash
# Environnement Python du projet sur PlaFRIM, à lancer une fois sur un frontal (pip passe par le proxy).
#
#   module load python/3.12.12 && bash plafrim/installer.sh cpu    # cluster de formation : JAX sur CPU, venv .venv
#   bash plafrim/installer.sh gpu                                   # PlaFRIM principal : JAX CUDA 12, venv /beegfs
#   PYTHON=python3.12 bash plafrim/installer.sh gpu                 # autre interpréteur
#
# cpu : venv dans le projet (≈ 1 Go). gpu : venv dans /beegfs/$USER, car la home est limitée et les bibliothèques
# CUDA installées par pip pèsent plusieurs Go. JAX récent demande Python >= 3.11 (3.12 pour JAX 0.12) : voir
# plafrim/README.md si le python3 du système est plus ancien (module, uv).
set -euo pipefail

MODE=${1:?usage : bash plafrim/installer.sh cpu|gpu}
RACINE=$(cd "$(dirname "$0")/.." && pwd)
case $MODE in
    cpu) VENV=${VENV:-$RACINE/.venv};          JAX=jax ;;
    gpu) VENV=${VENV:-/beegfs/$USER/venv_sna}; JAX="jax[cuda12]" ;;
    *)   echo "mode inconnu : $MODE (cpu ou gpu)" >&2; exit 1 ;;
esac
PY=${PYTHON:-python3}

echo "Python : $($PY --version 2>&1) ($(command -v $PY))"
if ! $PY -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
    echo "Python >= 3.11 requis : charger un module récent ou utiliser uv (plafrim/README.md, § Python)." >&2
    exit 1
fi

$PY -m venv "$VENV"
"$VENV/bin/pip" install --no-cache-dir -q -U pip
"$VENV/bin/pip" install --no-cache-dir -q -U -r "$RACINE/requirements.txt" "$JAX"
"$VENV/bin/python" -c "import numpy, scipy, matplotlib, jax, optax
print('numpy', numpy.__version__, '| scipy', scipy.__version__, '| jax', jax.__version__, '| optax', optax.__version__)"
echo
echo "Installé dans $VENV ($(du -sh "$VENV" | cut -f1)). Les scripts de plafrim/ l'activent seuls (plafrim/env.sh)."
echo "Vérification sur un nœud de calcul : plafrim/verifier.sh (plafrim/README.md, § 3)."
