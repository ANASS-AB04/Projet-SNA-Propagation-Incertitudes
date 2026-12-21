"""Vérification de la Liouville en volumes finis par nuage (reduction/liouville.py : MateriauxLatents.grille,
VolumesFinisNuages) et des outils du nombre de modes (main_modes.py), sur CPU.

Chaque test compare à une valeur connue et s'arrête sur un assert s'il sort de sa tolérance :
    1. grille de matériaux latents : poids de somme 1 ; moments de eta contre la loi exacte (gaussienne : règle des
       trapèzes sur R restreinte à [-a, a], erreur géométrique en 1/h^2 ; uniforme : variance 1 - 1/k^2 exactement) ;
       grille dilatée à la variance 1 ; aller-retour nu(eta) -> p(nu) = eta (la normalisation de reduction/pinn.loi_jax) ;
       refus d'une grille trop grossière pour être dilatée ;
    2. volumes finis par nuage = volumes finis existants : boîte commune, POD (nu entier) + Galerkin, contre
       VolumesFinis et Statistiques.depuis_volumes_finis ; variété plate (N = 0) = POD (nu entier) : même vitesse, mêmes
       statistiques (tout le chemin « décodé nuage par nuage avec son matériau ») ;
    3. un seul nuage : boîte et pas de temps propres = boîte commune, au bit près ;
    4. théorie exacte du schéma discret, vitesse constante c (translation, u = z) : la moyenne de la densité avance
       de c t exactement ; la variance croît de |c| dz t - c^2 sum dt_n^2 (diffusion numérique de l'upwind, pas
       raccourcis compris) ; W2^2 = dérive^2 + tr Cov ; W1 <= W2 ; puis, sur un vrai transport : masse 1, densités
       positives, dérive <= W2, W1 <= W2 ;
    5. ordres de convergence des volumes finis vers les caractéristiques de la même dynamique (POD, trois grilles) :
       environ 1 sur E[T(t)] ; entre 1/2 (Delarue & Lagoutière, 2011) et 1 dans le plan latent (W1 au Dirac exact,
       la largeur initiale 2 dz étant d'ordre 1) ;
    6. main_modes.py : Parseval (sum sigma^2 = |X - ubar|_F^2), Weyl (|sigma_i(X_BDF) - sigma_i(X_N)| <= |E_BDF|_2) sur
       les clichés de main.py ; Eckart-Young (queue de projection sur les modes de la SVD = somme des sigma^2 restants) ;
    7. produit A(nu) D par les trois diagonales (GalerkinVariete, en O(N)) : diagonales = entrées de la matrice dense,
       vitesses et résidus de Galerkin identiques à ceux du produit dense (à l'arrondi près).

Prérequis : main.py (clichés et POD), main_variete.py (décodeur entraîné, test 7).
Durée : environ 30 s.
"""
import sys
import time
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))                                    # rend les paquets importables
from chaleur.solveurs_jax import appareil                              # float64 de JAX : en premier
import jax
import jax.numpy as jnp
from chaleur.cas import CAS, M, temperature_moyenne
from reduction.modeles import RESULTATS, ModeleComplet, ModelePOD
from reduction.liouville import (Caracteristiques, DynamiqueLatente, ErreursReference, GalerkinPOD, MateriauxLatents,
                                 Statistiques, VolumesFinis, VolumesFinisNuages)
from reduction.pinn import loi_jax
from reduction.variete import GalerkinVariete, VarieteConditionnee, charger, operateurs, operateurs_tridiagonaux
import main_modes
from validation.solutions_exactes import trajectoires_fines

t = np.linspace(0, 1, 51)
debut = time.perf_counter()


def titre(s):
    print(f"\n{s}")


# 1. Grille de matériaux latents --------------------------------------------------------------------------------------
titre("1. Grille de matériaux latents eta = p(nu)")
cas = CAS["conductivite"]
erreurs = {}
for k in (6, 8, 10):
    g = MateriauxLatents.grille(cas, k, 4.5)
    e1 = g.eta[:, 0]
    w1 = np.bincount(np.unique(e1, return_inverse=True)[1], g.poids)   # loi marginale de eta_1
    eta1 = np.unique(e1)
    assert abs(g.poids.sum() - 1) < 1e-14 and len(g) == k**M
    assert abs(w1 @ eta1) < 1e-15                                       # symétrique
    erreurs[k] = w1 @ eta1**2 - 1
# k pair : noeuds (i + 1/2) h. Formule de Poisson, premier terme : h sum phi = 1 - 2 eps, h sum eta^2 phi =
# 1 - 2 (1 - w^2) eps, avec w = 2 pi / h et eps = exp(-w^2 / 2), d'où var - 1 = 2 w^2 eps (Trefethen & Weideman, 2014)
poisson = {k: 2 * (2 * np.pi * (k - 1) / 9.0)**2 * np.exp(-2 * np.pi**2 * ((k - 1) / 9.0)**2) for k in erreurs}
print("  gaussienne tronquée à ±4,5, var(eta) - 1 : " + ", ".join(
    f"k = {k} : {e:.2e} (Poisson : {poisson[k]:.2e})" for k, e in erreurs.items()))
for k in (6, 8):                                                        # régime des trapèzes sur R
    assert abs(erreurs[k] / poisson[k] - 1) < 0.02, (k, erreurs[k], poisson[k])
assert abs(erreurs[10]) < 2e-5                                          # puis la masse au-delà de ±(a + h/2)
g = MateriauxLatents.grille(cas, 10, 3.0, variance_unite=True)
assert abs(np.sum(g.poids * g.eta[:, 0]**2) - 1) < 1e-14
eta_retour = np.asarray(loi_jax(cas)[1](jnp.asarray(g.nus)))
print(f"  aller-retour p(nu(eta)) - eta : {np.abs(eta_retour - g.eta).max():.1e} (conductivité)")
assert np.abs(eta_retour - g.eta).max() < 1e-13
try:
    MateriauxLatents.grille(cas, 3, 4.5, variance_unite=True)
    raise AssertionError("grille 3 points sur ±4,5 dilatée à la variance 1 : refus attendu")
except ValueError as e:
    print(f"  refus attendu : {e}")
cas_s = CAS["source"]
for k in (3, 6, 10):
    g = MateriauxLatents.grille(cas_s, k)
    var = np.sum(g.poids * g.eta[:, 0]**2)
    assert abs(var - (1 - 1 / k**2)) < 1e-14, (k, var)
    gu = MateriauxLatents.grille(cas_s, k, variance_unite=True)
    assert abs(np.sum(gu.poids * gu.eta[:, 0]**2) - 1) < 1e-14
    assert np.abs(np.asarray(loi_jax(cas_s)[1](jnp.asarray(gu.nus))) - gu.eta).max() < 1e-14
    assert gu.nus.min() > 0.5 and gu.nus.max() < 1.5                   # dans le support
print("  uniforme (source) : variance 1 - 1/k^2 exacte, grille dilatée de variance 1, aller-retour exact, dans le support")


# 2. Volumes finis par nuage = volumes finis existants ---------------------------------------------------------------
titre("2. Volumes finis par nuage contre les volumes finis existants (POD, nu entier) et variété plate")
nom = "source"
pod3 = ModelePOD(nom, d_u=2, d_nu=3)
dyn = GalerkinPOD(pod3)
mat = MateriauxLatents.grille(CAS[nom], 3)
Z = dyn.trajectoires_latentes(mat.nus, t)
a = Statistiques.depuis_volumes_finis("vf", VolumesFinis(60, 24, moteur="jax").transporter(dyn, mat, t, chemins=Z),
                                      dyn, mat)
b = VolumesFinisNuages(60, 24, boite="commune").transporter(dyn, mat, t, chemins=Z)
ecarts = dict(E_T=np.abs(a.E_T - b.E_T).max(), sd_T=np.abs(a.sd_T - b.sd_T)[1:].max() / a.sd_T[1:].min(),
              E_u=np.abs(a.E_u - b.E_u).max(), sd_u=(np.abs(a.sd_u - b.sd_u)[1:] / a.sd_u[1:].max()).max(),
              Q_T=(np.abs(a.Q_T - b.Q_T)[:, 1:] / a.sd_T[1:]).max(), E_Teq=abs(a.E_Teq - b.E_Teq),
              sd_Teq=abs(a.sd_Teq - b.sd_Teq))
print("  POD source, 27 nuages, 60 x 24, boîte commune : " + ", ".join(f"{k} {v:.1e}" for k, v in ecarts.items()))
assert ecarts["E_T"] < 1e-13 and ecarts["sd_T"] < 1e-11 and ecarts["E_u"] < 1e-12 and ecarts["sd_u"] < 1e-10
assert ecarts["Q_T"] < 2e-3                                            # résolution de l'histogramme de T (2^17 classes)
assert ecarts["E_Teq"] < 1e-14 and ecarts["sd_Teq"] < 1e-14
masse, min_P = np.abs(b.extra["masse_totale"] - 1).max(), b.extra["min_P"]
l = b.extra["latent"]

nom = "conductivite"
pod3 = ModelePOD(nom, d_u=2, d_nu=3)
pod_c = GalerkinPOD(pod3)
U_app, _ = ModeleComplet(nom).resoudre(np.load(RESULTATS / f"monte_carlo_{nom}.npz")["nu"][:40], t)
v_plate = VarieteConditionnee.depuis_pod(pod3.rom.pod, nom, U_app)    # normalisation des entrées seulement
v_plate.theta = v_plate.init(jax.random.PRNGKey(0))                    # dernière couche nulle : N = 0
plate = GalerkinVariete(v_plate, "plate")
mat = MateriauxLatents.grille(CAS[nom], 2)
zs = np.random.default_rng(0).normal(size=(64, 2)) * [1.5, 0.8] + [-1.0, 0.0]
gv, gp = plate.vitesse(zs, mat.nus), pod_c.vitesse(zs, mat.nus)
e_v = np.abs(gv - gp).max() / np.abs(gp).max()
Zp = pod_c.trajectoires_latentes(mat.nus, t)
sp = VolumesFinisNuages(40, 16).transporter(pod_c, mat, t, chemins=Zp)
sv = VolumesFinisNuages(40, 16).transporter(plate, mat, t, chemins=Zp, equilibres=pod_c.equilibres_latents(mat.nus))
e_s = dict(E_T=np.abs(sp.E_T - sv.E_T).max(), sd_T=(np.abs(sp.sd_T - sv.sd_T)[1:] / sp.sd_T[1:]).max(),
           E_u=np.abs(sp.E_u - sv.E_u).max() / np.abs(sp.E_u).max(), W1=np.abs(sp.extra["latent"]["W1"] -
                                                                         sv.extra["latent"]["W1"]).max())
print(f"  variété plate = POD (conductivité, 8 nuages, 40 x 16) : vitesse {e_v:.1e} (rel.) ; "
      + ", ".join(f"{k} {v:.1e}" for k, v in e_s.items()))
assert e_v < 1e-11 and e_s["E_T"] < 1e-10 and e_s["sd_T"] < 1e-8 and e_s["E_u"] < 1e-10 and e_s["W1"] < 1e-10


# 3. Un seul nuage : boîte par nuage = boîte commune -----------------------------------------------------------------
titre("3. Un seul nuage : boîte et pas de temps propres = boîte commune, au bit près")
un = MateriauxLatents(mat.nus[3:4])
sa = VolumesFinisNuages(40, 16, boite="commune").transporter(pod_c, un, t)
sb = VolumesFinisNuages(40, 16, boite="nuage").transporter(pod_c, un, t)
identiques = all(np.array_equal(getattr(sa, k), getattr(sb, k)) for k in ("E_T", "sd_T", "Q_T", "E_u", "sd_u"))
identiques &= all(np.array_equal(sa.extra["latent"][k], sb.extra["latent"][k]) for k in ("W1", "W2", "derive"))
print(f"  identiques : {identiques}")
assert identiques


# 4. Théorie exacte du schéma, conservation, positivité, distances ---------------------------------------------------
titre("4. Upwind à vitesse constante : moyenne et variance exactes du schéma discret ; invariants")


class Translation(DynamiqueLatente):
    """dz/dt = c, u = z : les moments de u sont ceux de la densité discrète (centres des cellules)."""
    conditionne = False

    def __init__(self, c):
        self.c, self.z0 = np.asarray(c, dtype=float), np.zeros(2)

    def __str__(self):
        return f"translation {self.c}"

    def decoder(self, z):
        return np.asarray(z, dtype=float)

    def encoder(self, u):
        return np.asarray(u, dtype=float)

    def vitesse(self, z, nus):
        return np.broadcast_to(self.c, (len(nus),) + np.shape(z)).copy()

    def vitesse_materiaux(self, Z, nus):
        return np.broadcast_to(self.c, np.shape(Z)).copy()

    def trajectoires_latentes(self, nus, t):
        return np.broadcast_to(self.z0 + np.asarray(t)[:, None] * self.c, (len(nus), len(t), 2)).copy()

    def equilibres_latents(self, nus):
        return np.zeros((len(nus), 2))


tt = np.linspace(0, 0.5, 11)
for c in ((1.0, -0.5), (-0.3, 0.8)):
    tr = Translation(c)
    vf = VolumesFinisNuages(80, 80, marge=2.0)                         # marge large : aucune masse au bord
    s = vf.transporter(tr, MateriauxLatents(np.ones((1, M))), tt, equilibres=np.zeros((1, 2)))
    dz = np.array([s.extra["dz"][0][0], s.extra["dz"][1][0]])
    S = np.concatenate([[0.0], np.cumsum([sum(d**2 * n for d, n in g) for g in vf.programme(tt, s.extra["dt"])])])
    moy, var = s.E_u, s.sd_u**2
    e_moy = np.abs((moy - moy[0]) - tt[:, None] * tr.c).max()
    pred = np.abs(tr.c) * dz * tt[:, None] - tr.c**2 * S[:, None]
    e_var = np.abs((var - var[0]) - pred)[1:].max() / pred[1:].min()
    chemin = tr.trajectoires_latentes([0], tt)[0]
    l = s.extra["latent"]
    e_W2 = np.abs(l["W2"][0] - np.sqrt(np.sum((moy - chemin)**2, axis=1) + var.sum(axis=1))).max()
    e_der = np.abs(l["derive"][0] - np.linalg.norm(moy - chemin, axis=1)).max()
    print(f"  c = {c} : masse au bord {s.extra['masse_bord']:.0e} ; |Δmoyenne - c t| {e_moy:.1e} ; variance contre "
          f"|c| dz t - c^2 sum dt^2 : {e_var:.1e} (rel.) ; W2^2 = dérive^2 + tr Cov : {e_W2:.1e} ; dérive {e_der:.1e}")
    assert s.extra["masse_bord"] < 1e-12
    assert e_moy < 1e-13 and e_var < 1e-9 and e_W2 < 1e-13 and e_der < 1e-13
    assert np.all(l["W1"] <= l["W2"] * (1 + 1e-12))
for nom_s, st in (("POD source, boîte commune (test 2)", b), ("variété plate (test 2)", sv)):
    l = st.extra["latent"]
    m = np.abs(st.extra["masse_totale"] - 1).max()
    print(f"  {nom_s} : |masse - 1| {m:.0e}, min P {st.extra['min_P']:.0e}, W1 <= W2 et dérive <= W2 : "
          f"{bool(np.all(l['W1'] <= l['W2'] * (1 + 1e-12)) and np.all(l['derive'] <= l['W2'] * (1 + 1e-12)))}")
    assert m < 1e-12 and st.extra["min_P"] >= 0
    assert np.all(l["W1"] <= l["W2"] * (1 + 1e-12)) and np.all(l["derive"] <= l["W2"] * (1 + 1e-12))


# 5. Ordres de convergence vers les caractéristiques ------------------------------------------------------------------
titre("5. Ordres des volumes finis vers les caractéristiques de la même dynamique (POD source, 8 nuages)")
nom = "source"
dyn = GalerkinPOD(ModelePOD(nom, d_u=2, d_nu=3))
mat = MateriauxLatents.grille(CAS[nom], 2)
Z, Zs = dyn.trajectoires_latentes(mat.nus, t), dyn.equilibres_latents(mat.nus)
car = Statistiques.depuis_atomes("car", t, dyn.decoder(Z), dyn.decoder(Zs), mat.poids)
grilles, dE, W1 = ((50, 20), (100, 40), (200, 80)), [], []
for n1, n2 in grilles:
    s = VolumesFinisNuages(n1, n2).transporter(dyn, mat, t, chemins=Z, equilibres=Zs)
    dE.append(np.abs(s.E_T - car.E_T).max())
    W1.append((mat.poids @ s.extra["latent"]["W1"])[1:].max())
pente = lambda e: -np.polyfit(np.log([g[0] for g in grilles]), np.log(e), 1)[0]
print("  max_t |ΔE[T]| : " + ", ".join(f"{e:.2e}" for e in dE) + f" -> ordre {pente(dE):.2f} ; "
      "max_t sum_q w_q W1_q : " + ", ".join(f"{e:.2e}" for e in W1) + f" -> ordre {pente(W1):.2f}")
assert 0.8 < pente(dE) < 1.2
assert 0.45 < pente(W1) < 0.9


# 6. Outils du nombre de modes ----------------------------------------------------------------------------------------
titre("6. main_modes : Parseval, Weyl, Eckart-Young")
for nom in ("conductivite", "source"):
    mc = np.load(RESULTATS / f"monte_carlo_{nom}.npz")
    nus, tm = mc["nu"][:40], mc["t"]
    pb = CAS[nom].probleme(len(mc["x"]) if "x" in mc else 50)
    U_N, _, _, _ = trajectoires_fines(CAS[nom], nus, tm, pb.x, n_fin=len(pb.x))
    X_bdf, X_N = mc["u"][:40].reshape(-1, len(pb.x)), U_N.reshape(-1, len(pb.x))
    for norme in main_modes.NORMES:
        c = lambda X: main_modes.coordonnees(X, pb.h, norme)
        s_bdf, V = main_modes.svd_centree(c(X_bdf))
        s_N, _ = main_modes.svd_centree(c(X_N))
        _, E2 = main_modes.normes_bruit(c(X_bdf - X_N))
        parseval = abs(np.sum(s_bdf**2) / np.sum((c(X_bdf) - c(X_bdf).mean(0))**2) - 1)
        weyl = (np.abs(s_bdf - s_N) - E2).max() / E2
        Y = X_bdf - X_bdf.mean(0)
        Vx = np.linalg.svd(c(Y), full_matrices=False)[2].T if norme == "L2" else None
        if Vx is not None:
            q = main_modes.queue_projection(Y, Vx[:, :20], pb.h, norme)
            reste = np.sum(s_bdf**2) - np.append(0.0, np.cumsum(s_bdf[:20]**2))
            ey = np.abs(q - reste).max() / q[0]
        else:
            ey = 0.0
        print(f"  {nom}, {norme} : Parseval {parseval:.1e} ; Weyl max_i (|Δσ_i| - |E|_2) / |E|_2 = {weyl:.2f} (<= 0) ; "
              f"Eckart-Young {ey:.1e}")
        assert parseval < 1e-12 and weyl <= 1e-9 and ey < 1e-12


# 7. Produit A D tridiagonal ------------------------------------------------------------------------------------------
titre("7. Produit A(nu) D par les trois diagonales contre le produit dense")
for nom in ("conductivite", "source"):
    v, _, _ = charger(RESULTATS / f"variete_{nom}_complete.pkl")
    gal = GalerkinVariete(v)
    nus = np.load(RESULTATS / f"monte_carlo_{nom}.npz")["nu"][:16]
    Ad, b = operateurs(gal.affine, nus)
    At, bt = operateurs_tridiagonaux(gal.affine3, nus)
    i = np.arange(len(v.ubar))
    e_diag = max(np.abs(At[:, 1] - Ad[:, i, i]).max(), np.abs(At[:, 0, 1:] - Ad[:, i[1:], i[:-1]]).max(),
                 np.abs(At[:, 2, :-1] - Ad[:, i[:-1], i[1:]]).max(), np.abs(b - bt).max())
    Z = v.encoder(gal.pb.u0) + np.random.default_rng(0).normal(scale=0.5, size=(16, 200, 2))
    p = v.normaliser(jnp.asarray(nus))
    f_pts = jax.jit(jax.vmap(jax.vmap(v.galerkin_point, (None, 0, None, None, None)), (None, 0, 0, 0, 0)))
    gd, rd = f_pts(v.theta, jnp.asarray(Z), p, jnp.asarray(Ad), jnp.asarray(b))
    gt, rt = f_pts(v.theta, jnp.asarray(Z), p, jnp.asarray(At), jnp.asarray(b))
    eg, er = (float(jnp.abs(x - y).max() / jnp.abs(x).max()) for x, y in ((gd, gt), (rd, rt)))
    print(f"  {nom} : diagonales - entrées denses {e_diag:.0e} ; vitesses {eg:.1e}, résidus {er:.1e} (relatifs)")
    assert e_diag == 0 and eg < 1e-12 and er < 1e-12

print(f"\nTous les tests passent ({time.perf_counter() - debut:.0f} s, {appareil()}).")
