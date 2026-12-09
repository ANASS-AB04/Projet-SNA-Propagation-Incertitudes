"""Vérification de la propagation de Liouville réduite (reduction/liouville.py), POD ou PINN (CPU).

Chaque test compare à une valeur connue et s'arrête sur un assert s'il sort de sa tolérance :
    1. métriques pondérées (nœuds QMC, cellules de volumes finis) : quantiles moyens d'une loi discrète pondérée
       contre quantiles_moyens (poids égaux) et contre scipy (W1 exact, poids multiples de 1/L), formules fermées,
       moments pondérés ;
    2. interface commune des modèles (reduction/modeles.py) : ModeleComplet = ChaleurJAX, trajectoires latentes de
       la POD = GalerkinLineaire et décodage identique au bit près à ModelePOD.trajectoires.

Prérequis : main.py (POD), main_pinn.py (PINN).
"""
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))                                    # rend les paquets importables
from chaleur.solveurs_jax import ChaleurJAX                            # float64 de JAX : en premier
from chaleur import metriques as met
from chaleur.cas import CAS, M
from chaleur.monte_carlo import tirer
from reduction.modeles import ModeleParametrique, charger_modele

t = np.linspace(0, 1, 51)
debut = time.perf_counter()


def titre(s):
    print(f"\n{s}")


def repartition(a, w, y):
    """Fonction de répartition de la loi sum_i w_i d_(a_i), aux points y."""
    o = np.argsort(a)
    return np.concatenate([[0.0], np.cumsum(w[o])])[np.searchsorted(a[o], y, side="right")]


# 1. Métriques pondérées ------------------------------------------------------------------------------------------
titre("1. Métriques pondérées (lois discrètes : nœuds QMC, cellules de volumes finis)")
rng = np.random.default_rng(0)
L = 2**14
e_egaux = 0.0                                                       # poids égaux, n puissance de 2 : identiques
for n in (256, 4096, 2**15):
    x = rng.standard_normal(n)
    e_egaux = max(e_egaux, np.abs(met.quantiles_moyens_ponderes(x, np.full(n, 1 / n), L)
                                  - met.quantiles_moyens(x, L)).max())
e_quelconque = 0.0                                                  # n quelconque : arrondi de quantiles_moyens (x L)
for n in (37, 300):
    x = rng.standard_normal(n)
    e_quelconque = max(e_quelconque, np.abs(met.quantiles_moyens_ponderes(x, np.full(n, 1 / n), L)
                                            - met.quantiles_moyens(x, L)).max())
e_scipy = 0.0                                                       # poids multiples de 1/L : lois exactes
for n, m in [(300, 700), (5, 3), (1000, 2000)]:
    a, b = rng.standard_normal(n), 0.3 + 1.2 * rng.standard_normal(m)
    wa, wb = [(1 + rng.multinomial(L - k, np.full(k, 1 / k))) / L for k in (n, m)]
    Qa, Qb = met.quantiles_moyens_ponderes(a, wa, L), met.quantiles_moyens_ponderes(b, wb, L)
    y = np.concatenate([a, b])                                      # KS exact : sup atteint aux atomes
    ks = np.abs(repartition(a, wa, y) - repartition(b, wb, y)).max()
    e_scipy = max(e_scipy, abs(met.wasserstein_quantiles(Qa, Qb) - stats.wasserstein_distance(a, b, wa, wb)),
                  abs(met.ks_quantiles(Qa, Qb) - ks))
al = 3 / 8                                                          # loi à deux atomes : al d_0 + (1 - al) d_1, et d_1/4
Qa, Qb = met.quantiles_moyens_ponderes([0.0, 1.0], [al, 1 - al], L), np.full(L, 0.25)
fermees = {"W1 = 3/8 . 1/4 + 5/8 . 3/4": (met.wasserstein_quantiles(Qa, Qb), al / 4 + (1 - al) * 3 / 4),
           "W2^2 = 3/8 . 1/16 + 5/8 . 9/16": (met.wasserstein_quantiles(Qa, Qb, 2)**2, al / 16 + (1 - al) * 9 / 16),
           "KS = max(3/8, 5/8)": (met.ks_quantiles(Qa, Qb), 1 - al)}
e_fermees = max(abs(a - b) for a, b in fermees.values())
x, c = rng.standard_normal((64, 7)), rng.integers(1, 9, 64)        # poids entiers = atomes répétés
m, s = met.moyenne_ecart_type_ponderes(x, c)
X = np.repeat(x, c, axis=0)
e_moments = max(np.abs(m - X.mean(axis=0)).max(), np.abs(s - X.std(axis=0)).max())
x, w = rng.standard_normal((300, 5)), rng.random(300)              # plusieurs lois (colonnes), poids communs
Q = met.quantiles_moyens_ponderes(x, w, L)
e_colonnes = np.abs(Q[:, 3] - met.quantiles_moyens_ponderes(x[:, 3], w, L)).max()
e_moyenne = np.abs(Q.mean(axis=0) - w @ x / w.sum()).max()
print(f"  quantiles moyens, poids égaux : {e_egaux:.0e} (n = 2^k), {e_quelconque:.0e} (n quelconque) ; "
      f"W1 et KS pondérés contre scipy : {e_scipy:.0e} ;\n  formules fermées : {e_fermees:.0e} ; moments pondérés : "
      f"{e_moments:.0e} ; colonnes : {e_colonnes:.0e} ; moyenne conservée : {e_moyenne:.0e} ; "
      f"croissante : {bool(np.all(np.diff(Q, axis=0) >= 0))}")
assert e_egaux == 0 and e_quelconque < 1e-11 and e_scipy < 1e-12 and e_fermees < 1e-15 and e_moments < 1e-14
assert e_colonnes == 0 and e_moyenne < 1e-13 and np.all(np.diff(Q, axis=0) >= 0)

# 2. Interface commune des modèles -------------------------------------------------------------------------------
titre("2. Interface commune des modèles : complet, POD, PINN (20 matériaux par cas)")
try:
    ModeleParametrique()
    abstraite = False
except TypeError:
    abstraite = True
modeles = {}
for nom, cas in CAS.items():
    nus = tirer([cas.loi] * M, 20, 5)
    modeles[nom] = {m: charger_modele(m, nom) for m in ("complet", "pod", "pinn")}
    complet, pod = modeles[nom]["complet"], modeles[nom]["pod"]
    U_j, ue_j = ChaleurJAX(cas.probleme(), t).trajectoires(nus)
    U_c, ue_c = complet.resoudre(nus, t)
    e_complet = max(np.abs(U_c - U_j).max(), np.abs(ue_c - ue_j).max(), np.abs(complet.equilibres(nus) - ue_j).max())
    Z, Zs = pod.trajectoires_latentes(nus, t), pod.equilibres_latents(nus)
    identique = (np.array_equal(pod.trajectoires(nus, t), pod.ubar + Z @ pod.V.T)
                 and np.array_equal(pod.equilibres(nus), pod.ubar + Zs @ pod.V.T))
    r = pod.rom
    e_latent = max(max(np.abs(Z[i] - r.trajectoire(r.materiau.encoder(nu), t)).max(),
                       np.abs(Zs[i] - r.equilibre(r.materiau.encoder(nu))).max()) for i, nu in enumerate(nus))
    print(f"  {nom:12s} : complet / ChaleurJAX {e_complet:.0e} ; POD latente / GalerkinLineaire {e_latent:.0e} ; "
          f"décodage identique : {identique}")
    assert e_complet < 1e-14 and identique and e_latent < 1e-12
    assert all(isinstance(m, ModeleParametrique) for m in modeles[nom].values())
assert abstraite

print(f"\nVérification de la propagation de Liouville réduite : OK ({time.perf_counter() - debut:.0f} s)")
