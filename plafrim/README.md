# Calculs sur PlaFRIM

Monte Carlo de référence, entraînement des PINN, comparaison POD / PINN et variété conditionnée sur PlaFRIM. Documentation utilisateurs :
<https://plafrim-users.gitlabpages.inria.fr/doc/> (elle fait foi en cas de doute).

| Script | Rôle |
|---|---|
| `installer.sh cpu\|gpu` | venv Python avec JAX (CPU, ou CUDA 12 pour GPU) |
| `verifier.sh [gpu]` | sur un nœud de calcul : appareil vu par JAX, débit float32 / float64, tests du projet |
| `reference.sbatch` | `main_reference.py` : référence à 2^20 tirages et convergence |
| `pinn.sbatch` | `main_pinn.py` : entraînement des PINN d'un cas (ou d'un seul problème) |
| `comparaison.sbatch` | `main_comparaison.py` : POD et PINN contre le modèle complet et le continu |
| `variete.sbatch` | `main_variete.py` : variété conditionnée + Galerkin d'un cas (3 pertes en parallèle, puis évaluation) |
| `decodeurs.sbatch` | `main_variete.py --N --modes r` : jusqu'à 3 décodeurs à r modes en parallèle (cas, maillage, r), puis évaluations |
| `liouville_variete.sbatch` | `main_liouville_variete.py` : Liouville en volumes finis sur la variété, un cas et un maillage |
| `vitesses.sbatch` | `main_vitesses.py` : coûts hors ligne et en ligne, N = 50 à 1631 (nœud seul : mesures de temps) |
| `env.sh` | commun aux scripts : trouve et active le venv, se place à la racine du projet |

## Deux clusters

- **Cluster de formation** (`formation.plafrim.fr`, comptes d'enseignement) : nœuds `miriel` et `sirocco03`–`06`,
  24 cœurs Haswell et 128 Go chacun, une partition (`routage`, 3 jours au plus), home de 10 Go, pas de `/beegfs`.
  **Les GPU n'y servent pas à JAX** : ce sont des Tesla K40m (Kepler, sm_35) avec le pilote 470 (CUDA ≤ 11.4), alors
  que JAX demande CUDA ≥ 12 et une architecture ≥ sm_52 ; le module `cuda-toolkit/12.9.1` ne cible pas non plus
  sm_35. On y calcule donc sur CPU, un nœud entier par tâche.
- **PlaFRIM principal** (`ssh.plafrim.fr`, compte de recherche) : A100, V100, P100, utilisables par JAX en float64.
  Voir la dernière section.

Les commandes ci-dessous sont celles du cluster de formation.

## 1. Connexion et code

Dans `~/.ssh/config` de la machine locale (adapter le login) :

```
Host formation
    User votre_login
    Hostname plafrim
    ProxyJump votre_login@formation.plafrim.fr
```

La passerelle demande le mot de passe à chaque connexion. Pour enchaîner les commandes (ou laisser un outil les
lancer sans connaître le mot de passe), ouvrir une fois une connexion partagée, qui reste active 10 h :

```bash
ssh -o ControlMaster=yes -o ControlPersist=10h -o ControlPath=~/.ssh/plafrim-sna.sock formation true
ssh -o ControlPath=~/.ssh/plafrim-sna.sock formation squeue -u '$USER'     # réutilise la connexion
ssh -o ControlPath=~/.ssh/plafrim-sna.sock -O exit formation               # la fermer
```

Copier le code (depuis la racine du projet, sur la machine locale) :

```bash
rsync -av -e "ssh -o ControlPath=$HOME/.ssh/plafrim-sna.sock" --exclude .venv --exclude .git \
      --exclude __pycache__ --exclude resultats --exclude presentation ./ formation:projet_SNA/
```

## 2. Python et JAX (une fois, sur le frontal)

Le `python3` du système est en 3.9 ; JAX récent demande Python ≥ 3.11 (3.12 pour JAX 0.12). `pip` atteint PyPI.

```bash
cd ~/projet_SNA
module load python/3.12.12
bash plafrim/installer.sh cpu          # venv dans ~/projet_SNA/.venv (≈ 1 Go), JAX pour CPU
```

Les tâches n'ont pas besoin du module : le venv pointe vers l'interpréteur.

## 3. Vérifier l'installation (nœud de calcul)

```bash
sinfo -N -o "%12N %5c %8m %10T %f"                       # nœuds, cœurs, mémoire, état (~ : éteint, démarre à la demande)
srun --exclusive --time=00:20:00 bash plafrim/verifier.sh
```

Attendu : `backend : cpu`, environ 400 Gflop/s en float64 sur un nœud de 24 cœurs, puis
`Vérification du code JAX (...) : OK` (≈ 1 min). Le message « An NVIDIA GPU may be present on this machine, but a
CUDA-enabled jaxlib is not installed » est normal sur les nœuds `sirocco` (K40m inutilisables).

## 4. Lancer les calculs

Depuis `~/projet_SNA`. Chaque tâche prend un nœud entier ; les nœuds éteints mettent quelques minutes à démarrer.

```bash
for cas in conductivite source; do                  # 4 entraînements en parallèle
  for p in transitoire stationnaire; do sbatch plafrim/pinn.sbatch $cas $p; done
done
squeue -u $USER                                     # suivi ; journaux dans plafrim/sna-pinn-<tâche>.out
```

`resultats/pinn_<cas>_entrainement.png` regroupe les PINN déjà enregistrés du cas : il est complet quand les deux
tâches du cas sont finies (`python main_pinn.py --cas <cas> --figure` le refait).

La comparaison demande les tirages de la référence et les trajectoires d'apprentissage de la POD. Les copier depuis
la machine locale, ou relancer `reference.sbatch`, puis :

```bash
rsync -av -e "ssh -o ControlPath=$HOME/.ssh/plafrim-sna.sock" resultats/reference_*.npz \
      resultats/monte_carlo_*.npz formation:projet_SNA/resultats/       # depuis la machine locale
sbatch plafrim/comparaison.sbatch conductivite                         # puis source
```

La variété conditionnée par le matériau demande les mêmes données, plus les PINN pour sa ligne de comparaison
(facultative). Chaque tâche entraîne les trois décodeurs d'un cas en parallèle (pertes `l2`, `energie`, `complete`,
un tiers du nœud chacun), puis les évalue ensemble :

```bash
rsync -av -e "ssh -o ControlPath=$HOME/.ssh/plafrim-sna.sock" resultats/reference_*.npz \
      resultats/monte_carlo_*.npz resultats/pinn_*.pkl formation:projet_SNA/resultats/   # depuis la machine locale
sbatch plafrim/variete.sbatch conductivite
sbatch plafrim/variete.sbatch source               # journaux : plafrim/sna-variete-<tâche>[-<perte>].out
```

Enchaînement par dépendances : `sbatch --dependency=afterok:<tâche1>:<tâche2> plafrim/comparaison.sbatch source`.

**Liouville sur la variété, autres maillages, coûts** (note [`docs/liouville_variete.md`](../docs/liouville_variete.md)).
Les clichés BDF des maillages N = 74 et 101 (`main.py --N`) et le nombre de modes (`main_modes.py`) se calculent en
local en quelques minutes ; les copier avec les décodeurs à N = 50 :

```bash
rsync -av -e "ssh -o ControlPath=$HOME/.ssh/plafrim-sna.sock" resultats/monte_carlo_*.npz resultats/modes_*.npz \
      resultats/reference_*.npz resultats/variete_*.pkl formation:projet_SNA/resultats/   # depuis la machine locale
```

Puis, sur le frontal (les numéros de tâches de `sbatch --parsable` servent aux dépendances) :

```bash
r1=$(sbatch --parsable plafrim/reference.sbatch conductivite --N 74 --sans-convergence)
r2=$(sbatch --parsable plafrim/reference.sbatch conductivite --N 101 --sans-convergence)
r3=$(sbatch --parsable plafrim/reference.sbatch source --N 74 --sans-convergence)
r4=$(sbatch --parsable plafrim/reference.sbatch source --N 101 --sans-convergence)
d1=$(sbatch --parsable --dependency=afterok:$r1:$r2:$r3 plafrim/decodeurs.sbatch \
     "conductivite 74 19" "conductivite 101 23" "source 74 2")
d2=$(sbatch --parsable --dependency=afterok:$r4 plafrim/decodeurs.sbatch "source 101 2")
sbatch --dependency=afterok:$d1 plafrim/liouville_variete.sbatch conductivite --N 74   # idem --N 101, source
```

À N = 50, la Liouville sur la variété (`--quadrature --convergence`) et les coûts ont été calculés en local ;
`liouville_variete.sbatch` et `vitesses.sbatch` permettent de les refaire sur un nœud.

Les valeurs de r sont celles de `main_modes.py` (tableau de `resultats/modes_<cas>.png`). Une référence à
N = 101 dure environ 45 min sur 24 cœurs (coût en N^3) ; un essai à 2^14 tirages (`--n-ref 14`, qui écrit le même
fichier, remplacé ensuite par la vraie référence) cale la limite de temps si besoin.

Autres réglages : les options de `main_pinn.py` suivent le problème, par exemple
`sbatch plafrim/pinn.sbatch source transitoire --adam 40000 --largeur 96`.

## 5. Rapatrier les résultats

Depuis la machine locale :

```bash
rsync -av -e "ssh -o ControlPath=$HOME/.ssh/plafrim-sna.sock" \
      --include="pinn_*" --include="comparaison_*" --include="reference_*" --include="variete_*" \
      --include="liouville_variete_*" --include="vitesses_*" --exclude="*" \
      formation:projet_SNA/resultats/ resultats/
```

## PlaFRIM principal (GPU)

Même déroulé, avec trois différences :

- connexion par `ssh.plafrim.fr` puis les frontaux `devel01` / `devel02` (section « Connexion » de la doc) ;
- installation : `bash plafrim/installer.sh gpu` (venv dans `/beegfs/$USER/venv_sna` : les bibliothèques CUDA de
  `pip` pèsent plusieurs Go) ; un module Python ≥ 3.11 ou `uv python install 3.12` si le système est trop ancien ;
- GPU réservé par contrainte, sans `--gres` : `srun --exclusive -C "sirocco&a100" --time=00:20:00 bash
  plafrim/verifier.sh gpu`, puis `sbatch -C "sirocco&a100" plafrim/pinn.sbatch conductivite`, etc.

Tout est en float64 : A100 (`sirocco21`–`25`) de préférence, V100 (`sirocco14`–`16`) ou P100 (`sirocco07`–`13`)
sinon ; éviter les RTX8000 (`sirocco18`–`20`), lents en float64.
