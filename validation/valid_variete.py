"""Vérification de l'encodeur-décodeur conditionné et de la Galerkin sur la variété (reduction/variete.py), CPU.

Chaque test compare à une valeur connue et s'arrête sur un assert s'il sort de sa tolérance :
    1. trajectoires exactes (diagonalisation de A(nu)) = ChaleurJAX (exponentielle de Padé, grille uniforme) ;
       décomposition affine A(nu), b(nu) = Chaleur1D.operateur ;
    2. réseau nul (N = 0) : décodeur = POD ; Galerkin sur la variété = GalerkinPOD(ModelePOD(d_nu = 3)) (champ,
       trajectoires par BDF contre trajectoires exactes, équilibres par Newton) ; les trois pertes = calcul numpy
       indépendant (expm, trapèzes en s) ; estimateur par lots sans biais ;
    3. réseau à poids aléatoires (correction non nulle) : E(D(z; nu)) = z ; jacobienne = différences finies ;
       J^T J >= I ; g = moindres carrés J g ≈ f (numpy) et J^T (f - J g) = 0 ; énergie Psi_nu(D(z(t))) décroissante ;
       tolérances de l'EDO ;
    4. équilibres (Newton) : |g(z*)| <= 1e-12, attractifs, limite des trajectoires ; |D(z*) - u*|_E = |f(D(z*))|_E* ;
    5. décodeurs entraînés (resultats/variete_{cas}_{perte}.pkl, main_variete.py) : borne a posteriori vraie pour
       chaque matériau de test et à chaque instant, et son efficacité ; Céa : |D(z*) - u*|_E <= |D(E u*) - u*|_E ;
    6. décodeurs entraînés : sur les matériaux de test, leur perte est plus petite que celle de la POD (N = 0).

Prérequis : main.py (POD) ; pour 5 et 6, main_variete.py (sinon ces tests sont sautés).
"""
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import expm

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))                                    # rend les paquets importables
from chaleur.solveurs_jax import ChaleurJAX                            # float64 de JAX : en premier
import jax
import jax.numpy as jnp

from chaleur.cas import CAS, M
from reduction.liouville import GalerkinPOD
from reduction.modeles import ModelePOD, RESULTATS
from reduction.pinn import init_reseau, loi_jax
from reduction.variete import (PERTES, Donnees, GalerkinVariete, Lots, VarieteConditionnee, charger,
                               decomposition_affine, operateurs, perte_jeu, trajectoires_exactes)

t = np.linspace(0, 1, 51)
debut = time.perf_counter()


def titre(s):
    print(f"\n{s}")


def materiaux(nom):
    """Matériaux de main.py : les 400 d'apprentissage de la POD, puis les 100 de test."""
    d = np.load(RESULTATS / f"monte_carlo_{nom}.npz")
    return d["nu"][:400], d["nu"][400:500]


def variete(nom, pod, n_app=16):
    """Variété conditionnée sur la POD, normalisée sur n_app matériaux d'apprentissage, réseau nul (la POD)."""
    pb = CAS[nom].probleme()
    app = Donnees(pb, materiaux(nom)[0][:n_app], 20, loi_jax(CAS[nom])[1])
    v = VarieteConditionnee.depuis_pod(pod, nom, app.X)
    v.theta = v.init(jax.random.PRNGKey(0))
    return v


def aleatoire(v, graine, echelle=0.25):
    """Paramètres à dernière couche aléatoire : correction N d'ordre l'écart-type des coefficients q."""
    theta = v.init(jax.random.PRNGKey(graine))
    W, b = theta[-1]
    c1, c2 = jax.random.split(jax.random.PRNGKey(graine + 1))
    theta[-1] = (echelle * jax.random.normal(c1, W.shape), echelle * jax.random.normal(c2, b.shape))
    return theta


def points_latents(v, forme, graine):
    """Points z (forme, d_u) tirés autour des données : mz + sz N(0, 1)."""
    rng = np.random.default_rng(graine)
    return np.asarray(v.mz) + np.asarray(v.sz) * rng.normal(size=(*forme, v.d_u))


def pertes_numpy(pb, pod, nus, n_temps):
    """Les trois pertes du décodeur POD (N = 0), sans reduction.variete : u(t) = u* + expm(t A)(u0 - u*) en chaque
    instant t = s^2, intégrales en temps par np.trapezoid en s (dt = 2 s ds), projection Pi = V V^T."""
    h, V, ub = pb.h, pod.V, pod.ubar
    s = np.arange(n_temps + 1) / n_temps
    P = V @ V.T
    tot = dict.fromkeys(PERTES, 0.0)
    for nu in nus:
        A, b = pb.operateur(nu)
        A = A.toarray()
        us = np.linalg.solve(A, -b)
        B = np.linalg.inv(-A)
        nE = lambda e: h * e @ (-A) @ e
        nL = lambda e: h * e @ e
        proj = lambda u: ub + P @ (u - ub)
        eE, eL, rE = [], [], []
        for tj in s**2:
            u = us + expm(tj * A) @ (pb.u0 - us)
            d = proj(u)
            f = A @ d + b
            r = f - P @ f
            eE.append(nE(u - d))
            eL.append(nL(u - d))
            rE.append(h * r @ B @ r)
        integrale = lambda q: np.trapezoid(2 * s * np.array(q), s)
        e0, es = nL(pb.u0 - proj(pb.u0)), us - proj(us)
        tot["l2"] += integrale(eL) + nL(es) + e0
        tot["energie"] += integrale(eE) + nE(es) + e0
        tot["complete"] += integrale(np.add(eE, rE)) + nE(es) + e0
    return {k: v / len(nus) for k, v in tot.items()}


# 1. Trajectoires exactes -----------------------------------------------------------------------------------------
titre("1. Trajectoires exactes (diagonalisation de A(nu)) = ChaleurJAX (Padé) ; décomposition affine")
for nom in CAS:
    pb = CAS[nom].probleme()
    nus = materiaux(nom)[1][:20]
    affine = decomposition_affine(pb)
    A, b = operateurs(affine, nus)
    e_aff = max(max(np.abs(A[i] - pb.operateur(nu)[0].toarray()).max() / np.abs(A[i]).max(),
                    np.abs(b[i] - pb.operateur(nu)[1]).max() / np.abs(b[i]).max()) for i, nu in enumerate(nus))
    U, Us = trajectoires_exactes(pb, nus, t, affine)
    Uj, Usj = ChaleurJAX(pb, t).trajectoires(nus, paquet=32)
    e_tr, e_eq = np.abs(U - Uj).max() / np.abs(Uj).max(), np.abs(Us - Usj).max() / np.abs(Usj).max()
    print(f"  {nom:12s} : décomposition affine {e_aff:.0e} ; trajectoires / ChaleurJAX {e_tr:.0e}, équilibres "
          f"{e_eq:.0e} (relatifs)")
    assert e_aff < 1e-14 and e_tr < 1e-12 and e_eq < 1e-12


# 2. Réseau nul : la POD ------------------------------------------------------------------------------------------
titre("2. Réseau nul (N = 0) : décodeur POD, Galerkin = GalerkinPOD (d_nu = 3), pertes, estimateur par lots")
for nom in CAS:
    pb = CAS[nom].probleme()
    nus = materiaux(nom)[1][:10]
    modele = ModelePOD(nom, d_u=2, d_nu=3)
    v = variete(nom, modele.rom.pod)
    gal, ref = GalerkinVariete(v), GalerkinPOD(modele)
    Z = points_latents(v, (10, 7), 0)
    e_dec = np.abs(v.decoder(Z, nus) - modele.rom.pod.decoder(Z)).max()
    e_z0 = np.abs(gal.z0 - ref.z0).max()
    G, Gr = gal.vitesse(Z[0], nus), ref.vitesse(Z[0], nus)
    e_vit = np.abs(G - Gr).max() / np.abs(Gr).max()
    Zg, Zr = gal.trajectoires_latentes(nus, t), ref.trajectoires_latentes(nus, t)
    e_traj = np.abs(Zg - Zr).max() / np.abs(Zr).max()
    Zs, Zsr = gal.equilibres_latents(nus), ref.equilibres_latents(nus)
    e_eq = np.abs(Zs - Zsr).max() / np.abs(Zsr).max()
    print(f"  {nom:12s} : décodeur / POD {e_dec:.0e}, z0 {e_z0:.0e} ; champ (rel.) {e_vit:.0e} ; trajectoires BDF / "
          f"exactes {e_traj:.0e} ({gal.evaluations[0]} évaluations) ; équilibres Newton / exacts {e_eq:.0e}")
    assert e_dec < 1e-13 and e_z0 < 1e-13 and e_vit < 1e-12 and e_traj < 1e-9 and e_eq < 1e-12

    test = Donnees(pb, nus[:6], 20, loi_jax(CAS[nom])[1])
    ref_np = pertes_numpy(pb, modele.rom.pod, nus[:6], 20)
    e_pertes = {p: abs(perte_jeu(v, v.theta, test, p)[0] / ref_np[p] - 1) for p in PERTES}
    print(f"  {'':12s}   pertes / numpy (rel.) : " + ", ".join(f"{p} {e:.0e}" for p, e in e_pertes.items())
          + f" ; valeurs " + ", ".join(f"{p} {ref_np[p]:.2e}" for p in PERTES))
    assert max(e_pertes.values()) < 1e-10

    lots = Lots(v, test, "complete", 8)
    exacte = perte_jeu(v, v.theta, test, "complete")[0]

    def estimation(cle):
        c1, c2 = jax.random.split(cle)
        I = lots.materiaux(c1, 3)
        J, echelle = lots.instants(c2, I)
        return lots.perte(v.theta, I, J, echelle, lots.tableaux)[0]

    K = 4000
    ests = np.asarray(jax.jit(jax.vmap(estimation))(jax.random.split(jax.random.PRNGKey(3), K)))
    ecart = (ests.mean() - exacte) / (ests.std() / np.sqrt(K))
    print(f"  {'':12s}   estimateur par lots (3 matériaux x 8 clichés, {K} lots) : moyenne / exacte "
          f"{ests.mean() / exacte:.4f}, écart {ecart:+.1f} écarts-types de la moyenne")
    assert abs(ecart) < 4


# 3. Réseau à poids aléatoires ------------------------------------------------------------------------------------
titre("3. Réseau aléatoire : E(D) = id, jacobienne, J^T J >= I, projection orthogonale, énergie décroissante, EDO")
for nom in CAS:
    pb = CAS[nom].probleme()
    nus = materiaux(nom)[1][:8]
    v = variete(nom, ModelePOD(nom, d_u=2, d_nu=2).rom.pod)
    v.theta = aleatoire(v, 10)
    gal = GalerkinVariete(v)
    Z = points_latents(v, (8, 50), 1)
    D = v.decoder(Z, nus)
    taille = np.abs(D - v.ubar - Z @ np.asarray(v.V).T).max() / np.abs(D - v.ubar).max()
    e_ed = np.abs(v.encoder(D) - Z).max() / np.abs(Z).max()

    p = v.normaliser(jnp.asarray(nus))
    jac = jax.vmap(jax.vmap(v.jacobienne_point, (None, 0, None)), (None, 0, 0))
    J = np.asarray(jac(v.theta, jnp.asarray(Z), p))                          # (Q, P, N, d_u)
    eps = 1e-6
    J_df = np.stack([(v.decoder(Z + eps * e, nus) - v.decoder(Z - eps * e, nus)) / (2 * eps)
                     for e in np.eye(v.d_u)], axis=-1)
    e_jac = np.abs(J - J_df).max() / np.abs(J).max()
    lam_min = np.linalg.eigvalsh(np.einsum("qpni,qpnj->qpij", J, J)).min()

    g, r = gal.galerkin(Z, nus)
    A, b = operateurs(gal.affine, nus)
    F = np.einsum("qij,qpj->qpi", A, D) + b[:, None, :]
    g_mc = np.array([[np.linalg.lstsq(J[q, i], F[q, i], rcond=None)[0] for i in range(Z.shape[1])]
                     for q in range(len(nus))])
    e_g = np.abs(g - g_mc).max() / np.abs(g_mc).max()
    e_orth = np.abs(np.einsum("qpni,qpn->qpi", J, r)).max() / np.abs(np.einsum("qpni,qpn->qpi", J, F)).max()
    e_r = np.abs(r - (F - np.einsum("qpni,qpi->qpn", J, g))).max() / np.abs(F).max()

    tf = np.linspace(0, 1, 401)
    Zt = gal.trajectoires_latentes(nus, tf)
    psi = gal.energie(Zt, nus)
    hausse = np.diff(psi, axis=1).max() / np.ptp(psi, axis=1).min()
    Zt2 = gal.trajectoires_latentes(nus, tf, rtol=1e-12, atol=1e-14)
    e_tol = np.abs(Zt - Zt2).max() / np.abs(Zt2).max()
    print(f"  {nom:12s} : correction |Vb N| / |u - ubar| jusqu'à {taille:.1e} ; E(D(z)) - z {e_ed:.0e} ; "
          f"jacobienne / diff. finies {e_jac:.0e} ; min lambda(J^T J) = {lam_min:.6f}")
    print(f"  {'':12s}   g / moindres carrés {e_g:.0e} ; J^T r {e_orth:.0e} ; r = f - J g {e_r:.0e} ; "
          f"Psi(D(z(t))) : plus forte hausse {hausse:.0e} (/ variation) ; EDO 1e-10 / 1e-12 {e_tol:.0e}")
    assert taille > 1e-3, "correction trop petite pour tester quoi que ce soit"
    assert e_ed < 1e-14 and e_jac < 1e-7 and lam_min > 1 - 1e-12
    assert e_g < 1e-10 and e_orth < 1e-12 and e_r < 1e-13
    assert hausse < 1e-10 and e_tol < 1e-8


# 4. Équilibres ---------------------------------------------------------------------------------------------------
titre("4. Équilibres (Newton) : |g(z*)|, stabilité, limite des trajectoires, |D(z*) - u*|_E = |f(D(z*))|_E*")
for nom in CAS:
    pb = CAS[nom].probleme()
    nus = materiaux(nom)[1][:20]
    v = variete(nom, ModelePOD(nom, d_u=2, d_nu=2).rom.pod)
    v.theta = aleatoire(v, 20)
    gal = GalerkinVariete(v)
    Zs = gal.equilibres_latents(nus)
    res = gal.residu_equilibre
    stab = gal.stabilite(nus, Zs)
    e_lim = np.abs(gal.trajectoires_latentes(nus, [0.0, 5.0])[:, -1] - Zs).max() / np.abs(Zs).max()
    A, b = operateurs(gal.affine, nus)
    us = np.linalg.solve(A, -b[..., None])[..., 0]
    D = v.decoder(Zs, nus)
    nE = np.sqrt(pb.h * np.einsum("qi,qij,qj->q", D - us, -A, D - us))
    F = np.einsum("qij,qj->qi", A, D) + b
    nEs = np.sqrt(pb.h * np.einsum("qi,qij,qj->q", F, np.linalg.inv(-A), F))
    e_id = np.abs(nE / nEs - 1).max()
    galerkin, projection = gal.minimum_global(nus, Zs)
    print(f"  {nom:12s} : |g(z*)| {res:.0e} ; max Re lambda(d_z g) {stab.max():.1f} ; z(5) / z* {e_lim:.0e} ; "
          f"identité E / E* {e_id:.0e} ; |D(z*) - u*|_E / |D(E u*) - u*|_E jusqu'à {(galerkin / projection).max():.3f}")
    assert res <= 1e-12 and (stab < 0).all() and e_lim < 1e-8 and e_id < 1e-10


# 5 et 6. Décodeurs entraînés -------------------------------------------------------------------------------------
titre("5. et 6. Décodeurs entraînés (main_variete.py) : borne a posteriori, Céa, perte contre la POD")
for nom in CAS:
    fichiers = {p: RESULTATS / f"variete_{nom}_{p}.pkl" for p in PERTES}
    if not any(f.exists() for f in fichiers.values()):
        print(f"  {nom:12s} : sauté (aucun resultats/variete_{nom}_*.pkl : lancer main_variete.py --cas {nom})")
        continue
    pb = CAS[nom].probleme()
    nus = materiaux(nom)[1]
    for perte, f in fichiers.items():
        if not f.exists():
            print(f"  {nom:12s} {perte:9s} : sauté ({f.name} absent)")
            continue
        v, cfg, _ = charger(f)
        gal = GalerkinVariete(v)
        tb, gauche, droite = gal.borne_a_posteriori(nus)
        vraie = (gauche <= droite * (1 + 1e-6)).all()
        efficacite = np.sqrt(droite[:, -1] / gauche[:, -1])
        galerkin, projection = gal.minimum_global(nus)
        cea = galerkin / projection
        test = Donnees(pb, nus, cfg.n_temps, v.normaliser)
        p_var, p_pod = perte_jeu(v, v.theta, test, perte)[0], perte_jeu(v, v.init(jax.random.PRNGKey(0)), test, perte)[0]
        print(f"  {nom:12s} {perte:9s} : borne vraie partout : {vraie} ; efficacité à t = 1 : moy. "
              f"{efficacite.mean():.1f}, max {efficacite.max():.1f} ; Céa |D(z*) - u*|_E / |D(E u*) - u*|_E max "
              f"{cea.max():.4f} ; perte de test {p_var:.2e} = {p_var / p_pod:.1e} x POD")
        assert vraie and (cea <= 1 + 1e-8).all() and p_var < p_pod

print(f"\nVérification de la variété conditionnée et de sa Galerkin : OK ({time.perf_counter() - debut:.0f} s)")
