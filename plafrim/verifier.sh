#!/bin/bash
# Vérifie, sur un nœud de calcul, que JAX calcule en float64 sur l'appareil attendu et que le code du projet passe ses
# tests (validation/valid_pinn.py, ≈ 1 à 2 min).
#
#   srun --exclusive --time=00:20:00 bash plafrim/verifier.sh                      # cluster de formation (CPU)
#   srun --exclusive -C "sirocco&a100" --time=00:20:00 bash plafrim/verifier.sh gpu    # PlaFRIM principal (A100)
#
# Avec l'argument gpu, échoue si JAX ne voit pas de GPU.
set -euo pipefail
ATTENDU=${1:-}
source "$(dirname "$0")/env.sh"

ATTENDU=$ATTENDU python - <<'EOF'
import os
import time
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

backend = jax.default_backend()
print("jax", jax.__version__, "| backend :", backend, "|", jax.devices())
if os.environ["ATTENDU"] == "gpu":
    assert backend == "gpu", "JAX ne voit pas le GPU : vérifier jax[cuda12] et le pilote (nvidia-smi)"
n = 8192 if backend == "gpu" else 4096
for dt in (jnp.float32, jnp.float64):                       # float64 lent sur RTX8000 : préférer A100, V100, P100
    x = jnp.ones((n, n), dt)
    (x @ x).block_until_ready()
    debut = time.perf_counter()
    (x @ x).block_until_ready()
    print(f"produit {n} x {n} en {jnp.dtype(dt).name} : {2 * n**3 / (time.perf_counter() - debut) / 1e9:.0f} Gflop/s")
EOF

echo "== Tests du code JAX (modèle complet, références, métriques, PINN)"
python validation/valid_pinn.py
echo "== Vérification terminée : OK"
