"""Vérification de la propagation de Liouville réduite (reduction/liouville.py), POD ou PINN (CPU).

Chaque test compare à une valeur connue et s'arrête sur un assert s'il sort de sa tolérance :
    1. métriques pondérées (nœuds QMC, cellules de volumes finis) : quantiles moyens d'une loi discrète pondérée
       contre quantiles_moyens (poids égaux) et contre scipy (W1 exact, poids multiples de 1/L), formules fermées,
       moments pondérés ;
    2. interface commune des modèles (reduction/modeles.py) : ModeleComplet = ChaleurJAX, trajectoires latentes de
       la POD = GalerkinLineaire et décodage identique au bit près à ModelePOD.trajectoires ;
    3. GalerkinPOD (dynamique affine en lot) : vitesse, équilibre = GalerkinLineaire ; trajectoire générique
       (exponentielle de Padé) = diagonalisation de ModelePOD ; stabilité ;
    4. inférence d'opérateurs : dérivées du PINN (jvp) contre différences finies ; opérateurs d'une dynamique affine
       connue retrouvés à 1e-8 ; sur les PINN, résidu de fermeture borné sur des matériaux non vus, stabilité ;
    5. VolumesFinis = main_liouville.py : copie mot pour mot de sa boucle sur son propre réduit (20 matériaux de test,
       3 grilles) : densités identiques au bit près (numpy), puis JAX = numpy ; ses erreurs de grille et son ordre ;
    6. volumes finis -> caractéristiques de la même dynamique (POD et PINN) : ordre ≈ 1, masse conservée, densités
       positives ;
    7. statistiques et erreurs contre la référence : nulles pour la référence elle-même ; moments pondérés ; complet
       aux nœuds QMC dans l'intervalle de confiance de la référence.

Prérequis : main.py (POD, réduit de main_liouville.py), main_pinn.py (PINN), main_reference.py (référence).
Durée : environ 4 min.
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
from chaleur.cas import CAS, M, temperature_moyenne
from chaleur.monte_carlo import tirer
from reduction.lineaire import POD, SousEspaceActif, GalerkinLineaire
from reduction.modeles import ModeleParametrique, charger_modele
from reduction.liouville import (MateriauxLatents, DynamiqueLatente, DynamiqueAffine, GalerkinPOD, InferenceOperateurs,
                                 inferer_operateurs, derivees_temps_pinn, Caracteristiques, VolumesFinis, Statistiques,
                                 ErreursReference)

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

# 3. GalerkinPOD -------------------------------------------------------------------------------------------------
titre("3. Dynamique latente GalerkinPOD contre GalerkinLineaire (20 matériaux par cas)")
for nom, cas in CAS.items():
    nus = tirer([cas.loi] * M, 20, 6)
    gal = GalerkinPOD(modeles[nom]["pod"])
    r = gal.modele.rom
    etas = r.materiau.encoder(nus)
    z = np.random.default_rng(1).standard_normal((7, 3, 2))
    v = np.array([r.vitesse(z, eta) for eta in etas])
    e_vit = np.abs(gal.vitesse(z, nus) - v).max() / np.abs(v).max()
    e_eq = np.abs(gal.equilibres_latents(nus) - np.array([r.equilibre(eta) for eta in etas])).max()
    e_pade = np.abs(DynamiqueAffine.trajectoires_latentes(gal, nus, t) - gal.trajectoires_latentes(nus, t)).max()
    identique = np.array_equal(gal.trajectoires(nus, t), modeles[nom]["pod"].trajectoires(nus, t))
    stab = gal.stabilite(nus).max()
    print(f"  {nom:12s} : vitesse (rel.) {e_vit:.0e}, équilibre {e_eq:.0e} ; trajectoire Padé / diagonalisation "
          f"{e_pade:.0e} ; décodage = ModelePOD : {identique} ; max Re lambda = {stab:.1f}")
    assert e_vit < 1e-12 and e_eq < 1e-12 and e_pade < 1e-12 and identique and stab < 0

# 4. Inférence d'opérateurs --------------------------------------------------------------------------------------
titre("4. Inférence d'opérateurs : dérivées du PINN, opérateurs connus retrouvés, fermeture sur les PINN")
for nom, cas in CAS.items():
    pinn, pod = modeles[nom]["pinn"], modeles[nom]["pod"]
    nus = tirer([cas.loi] * M, 8, 7)
    ts = np.array([0.003, 0.05, 0.4, 0.9])
    U, Ut = derivees_temps_pinn(pinn, nus, ts)
    e_u = np.abs(U - pinn.trajectoires(nus, ts)).max()
    d = 1e-6 * ts                                                   # différences centrées, pas relatif
    Udf = (pinn.trajectoires(nus, ts + d) - pinn.trajectoires(nus, ts - d)) / (2 * d)[None, :, None]
    e_df = np.abs(Ut - Udf).max() / np.abs(Ut).max()

    class AffineConnue(DynamiqueAffine):                            # opérateurs de la POD, nu non réduit
        A0, Am, c0, cm, z0 = pod.A0, pod.Am, pod.c0, pod.cm, pod.z0
        parametres = staticmethod(lambda nus: np.atleast_2d(nus))
        decoder, encoder = pod.rom.pod.decoder, pod.rom.pod.encoder

    connue = AffineConnue()
    nus_s = tirer([cas.loi] * M, 50, 8)
    s_ = np.arange(1, 101) / 100
    Z = connue.trajectoires_latentes(nus_s, s_**2)
    ops = inferer_operateurs(nus_s, Z, connue.vitesse_materiaux(Z, nus_s), 2 * s_ / 100)
    vrais = (pod.A0, pod.Am, pod.c0, pod.cm)                        # A0 = A(0) = 0 en conductivité : échelle globale
    e_ops = max(np.abs(a - b).max() for a, b in zip(ops, vrais)) / max(np.abs(b).max() for b in vrais)

    inf = InferenceOperateurs(pinn)
    val = MateriauxLatents.qmc(cas, 8)                              # matériaux jamais vus par l'apprentissage
    r_val, stab = inf.residu(val.nus), inf.stabilite(val.nus).max()
    f = inf.fermeture(pinn, val.nus, t)
    modeles[nom]["inference"] = inf
    print(f"  {nom:12s} : PINN jvp / évaluation {e_u:.0e}, / différences finies {e_df:.0e} ; opérateurs connus "
          f"retrouvés à {e_ops:.0e}\n{'':16s} résidu de fermeture : apprentissage {inf.residu_apprentissage:.1e}, "
          f"validation {r_val:.1e} ; max Re lambda = {stab:.1f} ;\n{'':16s} max_t |dT| (moyenne sur 256 matériaux) : "
          f"projection {f['projection : max_t |dT|'][0]:.1e}, dynamique apprise {f['dynamique : max_t |dT|'][0]:.1e}")
    assert e_u < 1e-13 and e_df < 1e-6 and e_ops < 1e-8 and r_val < 0.1 and stab < 0


# 5. VolumesFinis = main_liouville.py ----------------------------------------------------------------------------
class GalerkinCollegue(DynamiqueLatente):
    """Le réduit de main_liouville.py, matériau par matériau (rom.vitesse) : le test ne porte que sur l'algorithme."""

    def __init__(self, rom):
        self.rom, self.z0 = rom, rom.z0

    def decoder(self, z):
        return self.rom.pod.decoder(z)

    def encoder(self, u):
        return self.rom.pod.encoder(u)

    def vitesse(self, z, nus):
        return np.array([self.rom.vitesse(z, eta) for eta in self.rom.materiau.encoder(nus)])

    def trajectoires_latentes(self, nus, t):
        return np.array([self.rom.trajectoire(eta, t) for eta in self.rom.materiau.encoder(nus)])

    def equilibres_latents(self, nus):
        return np.array([self.rom.equilibre(eta) for eta in self.rom.materiau.encoder(nus)])


def liouville_collegue(rom, pod, etas, t, n1, n2):
    """Copie mot pour mot de la boucle de main_liouville.py (lignes 25 à 74) : E[T(t)], densités finales."""
    Q = len(etas)
    chemins = np.array([rom.trajectoire(eta, t) for eta in etas])
    bas, haut = chemins.min(axis=(0, 1)), chemins.max(axis=(0, 1))
    bas, haut = bas - 0.15 * (haut - bas), haut + 0.15 * (haut - bas)
    bords1, bords2 = np.linspace(bas[0], haut[0], n1 + 1), np.linspace(bas[1], haut[1], n2 + 1)
    c1, c2 = (bords1[1:] + bords1[:-1]) / 2, (bords2[1:] + bords2[:-1]) / 2
    dz1, dz2 = bords1[1] - bords1[0], bords2[1] - bords2[0]
    faces1 = np.stack(np.meshgrid(bords1, c2, indexing="ij"), axis=-1)
    faces2 = np.stack(np.meshgrid(c1, bords2, indexing="ij"), axis=-1)
    a1 = np.array([rom.vitesse(faces1, eta)[..., 0] for eta in etas])[:, 1:-1]
    a2 = np.array([rom.vitesse(faces2, eta)[..., 1] for eta in etas])[:, :, 1:-1]
    dt = 0.9 / (np.abs(a1).max() / dz1 + np.abs(a2).max() / dz2)
    Z1, Z2 = np.meshgrid(c1, c2, indexing="ij")
    z0 = rom.z0
    p0 = np.exp(-0.5 * (((Z1 - z0[0]) / (2 * dz1))**2 + ((Z2 - z0[1]) / (2 * dz2))**2))
    p0 /= p0.sum() * dz1 * dz2
    P = np.array([p0] * Q)
    T_cellule = temperature_moyenne(pod.decoder(np.stack([Z1, Z2], axis=-1)))
    E_T = np.empty(len(t))
    E_T[0] = (P * T_cellule).sum(axis=(1, 2)).mean() * dz1 * dz2
    s = 0.0
    for k in range(1, len(t)):
        while s < t[k]:
            h = min(dt, t[k] - s)
            F1 = a1 * np.where(a1 > 0, P[:, :-1, :], P[:, 1:, :])
            F2 = a2 * np.where(a2 > 0, P[:, :, :-1], P[:, :, 1:])
            P[:, :-1, :] -= h * F1 / dz1
            P[:, 1:, :] += h * F1 / dz1
            P[:, :, :-1] -= h * F2 / dz2
            P[:, :, 1:] += h * F2 / dz2
            P[P < 1e-200] = 0.0
            s += h
        E_T[k] = (P * T_cellule).sum(axis=(1, 2)).mean() * dz1 * dz2
    return E_T, P, T_cellule


titre("5. VolumesFinis contre la boucle de main_liouville.py (son réduit, ses 20 matériaux de test, ses 3 grilles)")
grilles = [(50, 20), (100, 40), (200, 80)]
for nom, cas in CAS.items():
    pb = cas.probleme()
    mc = np.load(RACINE / "resultats" / f"monte_carlo_{nom}.npz")
    t_mc, nus_mc, U_mc = mc["t"], mc["nu"], mc["u"]
    pod = POD(U_mc[:400], 2)
    materiau = SousEspaceActif(pb, nus_mc[:400], M, cas.phi, cas.phi_inv).avec_dimension(2)
    rom = GalerkinLineaire(pb, pod, materiau)
    dyn, mat = GalerkinCollegue(rom), MateriauxLatents.echantillon(nus_mc[400:420])
    T_chemins = temperature_moyenne(pod.decoder(dyn.trajectoires_latentes(mat.nus, t_mc))).mean(axis=0)
    erreurs, identiques, e_E, e_jax = [], True, 0.0, 0.0
    for n1, n2 in grilles:
        E_c, P_c, T_cellule = liouville_collegue(rom, pod, materiau.encoder(mat.nus), t_mc, n1, n2)
        nu_np = VolumesFinis(n1, n2).transporter(dyn, mat, t_mc)
        nu_jx = VolumesFinis(n1, n2, moteur="jax").transporter(dyn, mat, t_mc)
        E_np = (nu_np.masses * T_cellule).sum(axis=(1, 2))
        identiques = identiques and np.array_equal(nu_np.P, P_c)
        e_E = max(e_E, np.abs(E_np - E_c).max())
        e_jax = max(e_jax, np.abs(nu_jx.P - nu_np.P).max() / P_c.max())
        erreurs.append(np.abs(E_np - T_chemins).max())
    dz = [1 / n1 for n1, _ in grilles]
    ordre = np.log(erreurs[-2] / erreurs[-1]) / np.log(dz[-2] / dz[-1])
    print(f"  {nom:12s} : densités identiques au bit près : {identiques} ; |dE[T]| {e_E:.0e} ; JAX / numpy {e_jax:.0e} ;"
          f" erreurs de grille {' / '.join(f'{e:.1e}' for e in erreurs)}, ordre {ordre:.3f}")
    assert identiques and e_E < 1e-14 and e_jax < 1e-12

# 6. Volumes finis -> caractéristiques ---------------------------------------------------------------------------
titre("6. Volumes finis -> caractéristiques de la même dynamique (16 matériaux QMC, JAX)")
for nom, cas in CAS.items():
    mat = MateriauxLatents.qmc(cas, 4)
    for dyn in (GalerkinPOD(modeles[nom]["pod"]), modeles[nom]["inference"]):
        E_car = Caracteristiques().propager(dyn, mat, t).E_T
        erreurs, masse, positif = [], 0.0, True
        for n1, n2 in grilles:
            nu = VolumesFinis(n1, n2, moteur="jax").transporter(dyn, mat, t)
            T_cellule = temperature_moyenne(dyn.decoder(nu.centres))
            erreurs.append(np.abs((nu.masses * T_cellule).sum(axis=(1, 2)) - E_car).max())
            masse, positif = max(masse, np.abs(nu.masse_nuages - 1).max()), positif and nu.min_P >= 0
        ordre = np.log(erreurs[-2] / erreurs[-1]) / np.log(2)
        print(f"  {nom:12s} {str(dyn):42s} : max_t |dE[T]| {' / '.join(f'{e:.1e}' for e in erreurs)}, ordre "
              f"{ordre:.2f} ; masse conservée à {masse:.0e} ; positif : {positif}")
        assert 0.8 < ordre < 1.2 and masse < 1e-12 and positif

# 7. Statistiques et erreurs contre la référence -----------------------------------------------------------------
titre("7. Statistiques et erreurs contre la référence (2^20 tirages)")
for nom, cas in CAS.items():
    err = ErreursReference(nom)
    nulles = all(np.all(np.asarray(v) == 0) for k, v in err(err.ref).items() if k != "résumé"
                 for v in (v.values() if isinstance(v, dict) else [v]))
    mat = MateriauxLatents.qmc(cas, 8)
    s = Caracteristiques().propager(modeles[nom]["complet"], mat, err.t)
    U, U_eq = modeles[nom]["complet"].resoudre(mat.nus, err.t)
    T = temperature_moyenne(U)
    e_mom = max(np.abs(s.E_T - T.mean(axis=0)).max(), np.abs(s.sd_T - T.std(axis=0)).max(),
                np.abs(s.Q_T - met.quantiles_moyens(T, L)).max())
    e = err(s)
    rapport = (np.abs(s.E_T - err.ref.E_T)[1:] / err.ic_E_T[1:]).max()
    # Écarts appariés (contre une autre propagation) : nuls contre soi, E[T] direct, KS symétrique.
    s2 = Caracteristiques().propager(modeles[nom]["complet"], MateriauxLatents.qmc(cas, 8, graine=1), err.t)
    a, b = ErreursReference.contre(s, err.h)(s2), ErreursReference.contre(s2, err.h)(s)
    apparie = (all(np.all(np.asarray(v) == 0) for k, v in ErreursReference.contre(s, err.h)(s).items()
                   if k != "résumé" for v in (v.values() if isinstance(v, dict) else [v]))
               and a["E[T(t)]"]["Linf"] == np.abs(s2.E_T - s.E_T).max()
               and np.array_equal(a["KS T(t)"], b["KS T(t)"]) and a["KS T*"] == b["KS T*"])
    print(f"  {nom:12s} : erreurs de la référence contre elle-même nulles : {nulles} ; moments et quantiles "
          f"pondérés {e_mom:.0e} ; écarts appariés cohérents : {apparie} ;\n{'':16s} complet aux 256 nœuds QMC : "
          f"max_t |dE[T]| = {e['E[T(t)]']['Linf']:.1e} ({rapport:.1f} IC de la référence), |dE[T*]| = "
          f"{abs(e['E[T*]']):.1e} (IC {err.ic_E_Teq:.0e}) ; lois : max_t KS = {e['KS T(t)'].max():.1e}")
    assert nulles and e_mom < 1e-14 and rapport < 2 and apparie

print(f"\nVérification de la propagation de Liouville réduite : OK ({time.perf_counter() - debut:.0f} s)")
