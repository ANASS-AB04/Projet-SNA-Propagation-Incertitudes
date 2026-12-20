"""Nombre de modes et erreur de discrétisation : à partir de quel ordre la POD ne porte plus que du bruit.

Le plan latent a d_u = 2 dimensions, imposées par la Liouville en 2D (support d'A. Iollo, p. 2). Ce qui se choisit au
seuil, c'est le nombre de modes d* qu'une POD seule demanderait, et le nombre r de modes que corrige le décodeur
conditionné (reduction/variete.py ; jusqu'ici tout le complément, N - 2 = 48 modes à N = 50). Le seuil est le bruit des
clichés, mesuré et non choisi, aux mêmes matériaux (les 400 d'apprentissage de main.py) et aux mêmes instants :
    E_BDF  = X_BDF - X_N   tolérance du BDF des clichés de main.py (rtol 1e-6), qui donnent la base POD du décodeur ;
    E_disc = X_N - X_c     erreur de discrétisation : X_N exact en temps, X_c problème continu aux mêmes noeuds
                           (validation/solutions_exactes.continu) ;
    E_tot  = X_BDF - X_c   les deux.
Normes : L2(0, 1) (clichés x sqrt(h)) et énergie nominale |v|^2 = <v, -A(1) v>_h (semi-norme H1 discrète, celle de la
perte pour k = 1). Critères :
    - énergie : d* = min { d : |(I - P_d)(X - ubar)|^2 <= |E_disc|^2 }, P_d projecteur sur les d premiers modes de la
      base du décodeur, clichés d'apprentissage et bruit pondérés comme dans la perte : la réduction n'a pas à être
      plus précise que le modèle « vérité » ne l'est vis-à-vis de l'EDP (Quarteroni, Manzoni & Negri, 2016) ;
    - Weyl : |sigma_i(X + E) - sigma_i(X)| <= |E|_2 (Stewart & Sun, 1990) ; un sigma_i < |E|_2 peut venir du bruit seul ;
    - Wedin (1972) : sin theta(V_d(X_BDF), V_d(X_c)) <= |E_tot|_2 / (sigma_d(X_BDF) - sigma_{d+1}(X_c)) ; au-delà de
      d*, les modes dépendent du maillage : c'est l'erreur du schéma, pas la physique.
Le seuil de Gavish & Donoho (2014) vise un bruit blanc de niveau inconnu ; ici le bruit est structuré et mesuré.
Nombre de modes corrigés : r(N) = max(d*_L2, d*_H1) - 2 (au moins 0).

Moments, sans bruit Monte Carlo : E et sigma de T(t), de T* et de u, par la même quadrature (Gauss-Hermite q = 8 en
conductivité, formule affine, exacte, en source : validation/references.py) appliquée au modèle discret et au
continu ; erreur de discrétisation et ordre observé sur N + 1 = 51, 75, 102 (interfaces sur des noeuds).

Preuve a posteriori (--decodeurs) : le décodeur à r modes (main_variete.py --modes r) contre celui qui corrige tout le
complément (N - 2 modes), Galerkin sur la variété, contre le modèle discret et contre le continu : champs des 100
matériaux de test et moments de T par la même quadrature. Si le reste n'est que du bruit, les deux décodeurs ont la
même erreur contre le continu, même si le plus riche colle mieux au discret.

    python main_modes.py                          # les deux cas : resultats/modes_{cas}.npz et .png
    python main_modes.py --cas source --figure    # figure seule, depuis le .npz
    python main_modes.py --decodeurs              # ajoute la comparaison des décodeurs aux .npz (maillages entraînés)
Prérequis : python main.py --N 74 et --N 101 (clichés BDF des autres maillages).
"""
import argparse
import itertools
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from chaleur import metriques as met
from chaleur.cas import CAS, M, N, suffixe_maillage
from validation.references import moments_quadrature, noeuds_quadrature
from validation.solutions_exactes import N_FIN, continu, indices_noeuds, trajectoires_fines

RESULTATS = Path(__file__).resolve().parent / "resultats"
MAILLAGES = (50, 74, 101)                       # N + 1 = 51, 75, 102 : interfaces sur des noeuds
N_APP, N_TEMPS, D_U, Q_GH = 400, 100, 2, 8      # comme main_variete.py (Config) et main_reference.py (validation)
NORMES = ("L2", "H1")
D_ANGLES = 30                                   # angles principaux pour d = 1..30
COULEURS = ("#257de0", "#f47230", "#00b894")    # un maillage, une couleur (ordre fixe)


def coordonnees(X, h, norme):
    """Clichés (..., N) -> coordonnées dont la norme euclidienne est la norme voulue : L2(0, 1) (sqrt(h) X, trapèzes)
    ou énergie nominale |v|^2 = sum_i (v_{i+1} - v_i)^2 / h = <v, -A(1) v>_h, avec v_0 = v_{N+1} = 0."""
    if norme == "L2":
        return np.sqrt(h) * X
    zero = np.zeros(X.shape[:-1] + (1,))
    return np.diff(np.concatenate([zero, X, zero], axis=-1), axis=-1) / np.sqrt(h)


def svd_centree(X):
    """Valeurs singulières et modes (lignes) des clichés X (n, p) centrés."""
    _, s, Vt = np.linalg.svd(X - X.mean(axis=0), full_matrices=False)
    return s, Vt


def normes_bruit(E):
    """|E|_F et |E|_2 du bruit centré, celui qui perturbe la SVD des clichés centrés."""
    Ec = E - E.mean(axis=0)
    return float(np.linalg.norm(Ec)), float(np.linalg.norm(Ec, 2))


def premier_sous(queue, seuil):
    """Plus petit d tel que queue[d] <= seuil (len(queue) - 1 si aucun)."""
    ok = np.flatnonzero(queue <= seuil)
    return int(ok[0]) if len(ok) else len(queue) - 1


def queue_projection(Y, V, h, norme):
    """|(I - P_d) Y|^2 dans la norme voulue, d = 0..p : Y (n, N) (centré par ubar, pondéré), V (N, p) orthonormée."""
    C, R = Y @ V, Y.copy()
    q = [np.sum(coordonnees(R, h, norme)**2)]
    for j in range(V.shape[1]):
        R -= np.outer(C[:, j], V[:, j])
        q.append(np.sum(coordonnees(R, h, norme)**2))
    return np.array(q)


def sin_angles(Va, Vb, d_max):
    """sin du plus grand angle principal entre les sous-espaces des d premiers modes (lignes), d = 1..d_max."""
    return np.array([np.sqrt(max(0.0, 1.0 - np.linalg.svd(Va[:d] @ Vb[:d].T, compute_uv=False).min()**2))
                     for d in range(1, d_max + 1)])


def ordres_observes(res, maillages):
    """Pente de log e contre log h (moindres carrés) de chaque erreur de discrétisation ; nan si l'erreur est au
    niveau de l'arrondi (E[u*] : le schéma à trois points est exact aux noeuds pour u* quadratique par morceaux)."""
    h = np.array([res[n]["h"] for n in maillages])
    o = {}
    for k in res[maillages[0]]["erreurs"]:
        e = np.array([res[n]["erreurs"][k] for n in maillages])
        o[k] = float(np.polyfit(np.log(h), np.log(e), 1)[0]) if e.min() > 1e-12 else float("nan")
    return o


def etudier(nom, maillages):
    cas = CAS[nom]
    print(f"\n{cas.titre}")
    mc = {}
    for n in maillages:
        f = RESULTATS / f"monte_carlo_{nom}{suffixe_maillage(n)}.npz"
        if not f.exists():
            raise FileNotFoundError(f"{f.name} : lancer d'abord python main.py --N {n}")
        mc[n] = np.load(f)
    nus = mc[maillages[0]]["nu"][:N_APP]
    for n in maillages:                                                  # mêmes tirages à tous les maillages
        assert np.allclose(mc[n]["nu"][:N_APP], nus, rtol=1e-13, atol=0)
    t51 = mc[maillages[0]]["t"]
    s = np.arange(N_TEMPS + 1) / N_TEMPS
    t_s = s**2                                                           # instants de l'apprentissage (Donnees)
    w = 2 * s / N_TEMPS
    w[[0, -1]] *= 0.5
    w_app = np.append(w, 1.0)                                            # équilibre
    w_app[0] += 1.0                                                      # état initial
    w_app /= N_APP                                                       # pondération de la perte (Donnees.poids)

    # Problème continu aux noeuds des trois maillages, une fois
    debut = time.perf_counter()
    i_union = np.unique(np.concatenate([indices_noeuds(cas.probleme(n).x) for n in maillages]))
    x_union = (i_union + 1) / (N_FIN + 1)
    t_tous = np.concatenate([t51, t_s])
    Uc, uc_eq, _, _, methode = continu(nom, nus, t_tous, x_union)
    nus_q, poids = noeuds_quadrature(nom, Q_GH)
    Uc_q, uc_eq_q, Tc_q, Tc_eq_q, _ = continu(nom, nus_q, t51, x_union)
    print(f"  Continu ({methode}) : {len(nus)} matériaux d'apprentissage et {len(nus_q)} noeuds de quadrature, "
          f"{time.perf_counter() - debut:.0f} s")
    E_Tc, sd_Tc = moments_quadrature(nom, np.c_[Tc_q, Tc_eq_q], poids)

    res = {}
    for n in maillages:
        pb = cas.probleme(n)
        h = pb.h
        col = np.searchsorted(i_union, indices_noeuds(pb.x))
        U_N, _, u_N_eq, _ = trajectoires_fines(cas, nus, t_tous, pb.x, n_fin=n)          # exact en temps
        X_bdf = mc[n]["u"][:N_APP].reshape(-1, n)                       # base du décodeur (ModelePOD)
        X_N = U_N[:, :len(t51)].reshape(-1, n)
        X_c = Uc[:, :len(t51), col].reshape(-1, n)
        r = dict(h=h)

        # 1. Spectres et bruits (clichés de la base : 51 instants uniformes), normes L2 et H1
        for norme in NORMES:
            c = lambda X: coordonnees(X, h, norme)
            (s_bdf, V_bdf), (s_N, _), (s_c, V_c) = svd_centree(c(X_bdf)), svd_centree(c(X_N)), svd_centree(c(X_c))
            bruits = {k: normes_bruit(c(E)) for k, E in (("BDF", X_bdf - X_N), ("disc", X_N - X_c),
                                                         ("tot", X_bdf - X_c))}
            weyl = {k: int(np.sum(s_bdf > b[1])) for k, b in bruits.items()}
            # Weyl vérifié : |sigma_i(X_BDF) - sigma_i(X_N)| <= |E_BDF|_2, |sigma_i(X_N) - sigma_i(X_c)| <= |E_disc|_2
            assert np.all(np.abs(s_bdf - s_N) <= bruits["BDF"][1] * (1 + 1e-9) + 1e-14)
            assert np.all(np.abs(s_N - s_c) <= bruits["disc"][1] * (1 + 1e-9) + 1e-14)
            # Parseval : sum sigma^2 = |X - ubar|_F^2
            assert np.isclose(np.sum(s_bdf**2), np.sum((c(X_bdf) - c(X_bdf).mean(0))**2), rtol=1e-10)
            queue_svd = np.sum(s_bdf**2) - np.append(0.0, np.cumsum(s_bdf**2))
            d_ang = min(D_ANGLES, len(s_c) - 1)
            ecart = s_bdf[:d_ang] - s_c[1:d_ang + 1]
            r[norme] = dict(s_bdf=s_bdf, s_N=s_N, s_c=s_c, bruits=bruits, weyl=weyl, queue_svd=queue_svd,
                            d_energie_tot=premier_sous(queue_svd, bruits["tot"][0]**2),
                            d_energie_BDF=premier_sous(queue_svd, bruits["BDF"][0]**2),
                            sin=sin_angles(V_bdf, V_c, d_ang),
                            wedin=np.where(ecart > 0, bruits["tot"][1] / np.maximum(ecart, 1e-300), np.inf))

        # 2. Critère d'énergie sur les clichés d'apprentissage (exacts, t = s^2, équilibre), base du décodeur
        ubar = X_bdf.mean(axis=0)
        V = np.linalg.svd(X_bdf - ubar, full_matrices=False)[2].T       # modes POD euclidiens = pod.modes
        X_app = np.concatenate([U_N[:, len(t51):], u_N_eq[:, None]], axis=1)          # (400, 102, n)
        X_app_c = np.concatenate([Uc[:, len(t51):, col], uc_eq[:, None, col]], axis=1)
        sw = np.sqrt(w_app)[None, :, None]
        Y = (sw * (X_app - ubar)).reshape(-1, n)
        E = (sw * (X_app - X_app_c)).reshape(-1, n)
        for norme in NORMES:
            q = queue_projection(Y, V, h, norme)
            b2 = float(np.sum(coordonnees(E, h, norme)**2))
            r[norme].update(queue_app=q, bruit_app=b2, d_app=premier_sous(q, b2),
                            rel_app=float(np.sqrt(b2 / np.sum(coordonnees((sw * X_app_c).reshape(-1, n), h,
                                                                          norme)**2))))
        r["d_etoile"] = max(r[norme]["d_app"] for norme in NORMES)
        r["r"] = max(r["d_etoile"] - D_U, 0)

        # 3. Moments : discret contre continu, même quadrature
        U_q, T_q, u_q_eq, T_q_eq = trajectoires_fines(cas, nus_q, t51, pb.x, n_fin=n)
        E_T, sd_T = moments_quadrature(nom, np.c_[T_q, T_q_eq], poids)
        E_u, sd_u = moments_quadrature(nom, U_q, poids)
        E_uc, sd_uc = moments_quadrature(nom, Uc_q[..., col], poids)
        E_ue, sd_ue = moments_quadrature(nom, u_q_eq, poids)
        E_uec, sd_uec = moments_quadrature(nom, uc_eq_q[:, col], poids)
        r["moments"] = dict(E_T=E_T, sd_T=sd_T, E_Tc=E_Tc, sd_Tc=sd_Tc)
        r["erreurs"] = {
            "T(0)": abs(E_T[0] - E_Tc[0]),
            "E[T(t)] Linf (t > 0)": np.abs(E_T[1:-1] - E_Tc[1:-1]).max(),
            "E[T*]": abs(E_T[-1] - E_Tc[-1]),
            "sigma[T(t)] Linf": np.abs(sd_T[1:-1] - sd_Tc[1:-1]).max(),
            "sigma[T*]": abs(sd_T[-1] - sd_Tc[-1]),
            "E[u] L2 rel.": met.erreurs_statistique(E_u, E_uc, t51, h)["L2 rel."],
            "sigma[u] L2 rel.": met.erreurs_statistique(sd_u[1:], sd_uc[1:], t51[1:], h)["L2 rel."],
            "E[u*] L2 rel.": float(np.linalg.norm(E_ue - E_uec) / np.linalg.norm(E_uec)),
        }
        f_ref = RESULTATS / f"reference_{nom}{suffixe_maillage(n)}.npz"
        if f_ref.exists():                                              # même quadrature, autre solveur (JAX, expm)
            ref = np.load(f_ref)
            r["ecart_quadrature_reference"] = float(np.abs(ref["E_exact"] - E_T).max())
            r["ic_E_Teq"] = float(1.96 * ref["sd_Teq"] / np.sqrt(int(ref["n_ref"])))
            r["ic_E_T"] = float((1.96 * ref["sd_T"][1:] / np.sqrt(int(ref["n_ref"]))).max())
        res[n] = r

        L, H = r["L2"], r["H1"]
        print(f"  N = {n} : bruits L2 relatifs |E|_F / |X - ubar|_F : BDF {L['bruits']['BDF'][0] / np.sqrt(L['queue_svd'][0]):.1e}, "
              f"discrétisation {L['bruits']['disc'][0] / np.sqrt(L['queue_svd'][0]):.1e}")
        print(f"    Weyl (sigma_i > |E_tot|_2) : {L['weyl']['tot']} modes en L2, {H['weyl']['tot']} en H1 ; "
              f"énergie (base, E_tot) : {L['d_energie_tot']} en L2, {H['d_energie_tot']} en H1 ; "
              f"BDF seul : Weyl {L['weyl']['BDF']}, énergie {L['d_energie_BDF']} (L2)")
        print(f"    apprentissage (perte, base du décodeur) : d* = {L['d_app']} (L2), {H['d_app']} (H1) ; "
              f"erreur relative de discrétisation {L['rel_app']:.1e} (L2), {H['rel_app']:.1e} (H1) -> r = {r['r']}")
        print("    moments, discret - continu : " + ", ".join(f"{k} {v:.2e}" for k, v in r["erreurs"].items()))
        if "ecart_quadrature_reference" in r:
            print(f"    contrôle : quadrature ici et dans reference_{nom}{suffixe_maillage(n)}.npz : écart "
                  f"{r['ecart_quadrature_reference']:.1e} ; IC 95 % de la référence sur E[T*] {r['ic_E_Teq']:.1e}")

    hs = np.array([res[n]["h"] for n in maillages])
    ordres = ordres_observes(res, maillages)
    print("  Ordres observés (h = " + ", ".join(f"1/{round(1 / x)}" for x in hs) + ") : "
          + ", ".join(f"{k} {v:.2f}" if np.isfinite(v) else f"{k} exact aux noeuds" for k, v in ordres.items()))
    print("  Modes corrigés : " + ", ".join(f"r({n}) = {res[n]['r']}" for n in maillages))
    return dict(nom=nom, maillages=list(maillages), resultats=res, ordres=ordres, methode=methode)


def comparer_decodeurs(nom, n, r, n_test=100):
    """Décodeur à r modes contre tout le complément (n - 2 modes) au maillage n, par la Galerkin sur la variété :
    erreurs relatives L2 en (x, t) des champs des matériaux de test et max_t |ΔT|, contre le modèle discret (exact en
    temps) et contre le continu ; E et sigma de T(t) et de T* par la quadrature (sans bruit Monte Carlo).
    None si l'un des deux décodeurs manque."""
    from main_variete import materiaux                                   # JAX : seulement ici
    from chaleur.cas import temperature_moyenne
    from reduction.variete import GalerkinVariete, charger
    fichiers = {n - 2: RESULTATS / f"variete_{nom}_complete{suffixe_maillage(n)}.pkl",
                r: RESULTATS / f"variete_{nom}_complete_r{r}{suffixe_maillage(n)}.pkl"}
    if r in (0, n - 2) or not all(f.exists() for f in fichiers.values()):
        return None
    debut = time.perf_counter()
    cas, pb = CAS[nom], CAS[nom].probleme(n)
    t51 = np.load(RESULTATS / f"monte_carlo_{nom}{suffixe_maillage(n)}.npz")["t"]
    _, nus = materiaux(nom, N_APP, n_test, n)
    if cas.loi.dist.name == "uniform":
        # pas la formule affine (s = 0 et e_m : hors du support, où le décodeur n'a pas appris) : Gauss-Legendre 4^M
        # sur le support, exacte elle aussi pour le modèle discret et le continu (T affine en s)
        x, w = np.polynomial.legendre.leggauss(4)
        (a, b), i = cas.loi.support(), np.array(list(itertools.product(range(4), repeat=M)))
        nus_q, poids = (a + b) / 2 + (b - a) / 2 * x[i], np.prod((w / w.sum())[i], axis=1)
    else:
        nus_q, poids = noeuds_quadrature(nom, Q_GH)
    U_N, T_N, _, T_N_eq = trajectoires_fines(cas, nus, t51, pb.x, n_fin=n)
    U_c, _, T_c, T_c_eq, _ = continu(nom, nus, t51, pb.x)
    _, T_Nq, _, T_Nq_eq = trajectoires_fines(cas, nus_q, t51, pb.x, n_fin=n)
    _, _, T_cq, T_cq_eq, _ = continu(nom, nus_q, t51, pb.x)
    moments = lambda T, T_eq: moments_quadrature(nom, np.c_[T, T_eq], poids)
    (E_N, sd_N), (E_c, sd_c) = moments(T_Nq, T_Nq_eq), moments(T_cq, T_cq_eq)
    rel = lambda U, V: np.linalg.norm(U - V, axis=(-2, -1)) / np.linalg.norm(V, axis=(-2, -1))

    def ecarts(U, T, T_eq, E, sd):
        """Contre le discret (_N) et contre le continu (_c)."""
        e = {}
        for cle, (U_ref, T_ref, T_ref_eq, E_ref, sd_ref) in (("N", (U_N, T_N, T_N_eq, E_N, sd_N)),
                                                              ("c", (U_c, T_c, T_c_eq, E_c, sd_c))):
            if U is U_ref:
                continue
            e[f"champ_{cle}"] = rel(U, U_ref)
            e[f"T_{cle}"] = np.abs(T - T_ref).max(axis=1)
            e[f"T*_{cle}"] = np.abs(T_eq - T_ref_eq)
            e[f"E_{cle}"] = float(np.abs(E - E_ref)[1:].max())
            e[f"sd_{cle}"] = float((np.abs(sd - sd_ref)[1:] / sd_ref[1:]).max())
        return e

    res = {"discret": ecarts(U_N, T_N, T_N_eq, E_N, sd_N)}
    for rr, f in fichiers.items():
        v, _, _ = charger(f)
        gal = GalerkinVariete(v, f"r = {rr}")
        Z, Zq = gal.trajectoires_latentes(nus, t51), gal.trajectoires_latentes(nus_q, t51)
        Zs = gal.equilibres_latents(nus, z_init=Z[:, -1])
        Zqs = gal.equilibres_latents(nus_q, z_init=Zq[:, -1])
        U = gal.decoder(Z, nus)
        T_eq = temperature_moyenne(gal.decoder(Zs[:, None], nus)[:, 0])
        Tq, Tq_eq = temperature_moyenne(gal.decoder(Zq, nus_q)), temperature_moyenne(gal.decoder(Zqs[:, None], nus_q)[:, 0])
        res[rr] = ecarts(U, temperature_moyenne(U), T_eq, *moments(Tq, Tq_eq))
    res["duree"] = time.perf_counter() - debut
    print(f"  N = {n} : décodeur à r = {r} modes contre r = {n - 2} (Galerkin sur la variété), {len(nus)} matériaux de "
          f"test (moyenne / max) et quadrature ({len(nus_q)} noeuds) ; {res['duree']:.0f} s")
    print(f"    {'':22s}{'champ / discret':>20s}{'champ / continu':>20s}{'max_t|ΔT| / discret':>22s}"
          f"{'max_t|ΔT| / continu':>22s}{'E[T] / discret':>16s}{'E[T] / continu':>16s}{'σ[T] / continu':>16s}")
    for cle, e in res.items():
        if cle == "duree":
            continue
        mm = lambda x: f"{x.mean():.1e} / {x.max():.1e}" if x is not None else "—"
        print(f"    {('modèle discret' if cle == 'discret' else f'décodeur, r = {cle}'):22s}"
              f"{mm(e.get('champ_N')):>20s}{mm(e['champ_c']):>20s}{mm(e.get('T_N')):>22s}{mm(e['T_c']):>22s}"
              f"{(format(e['E_N'], '.1e') if 'E_N' in e else '—'):>16s}{e['E_c']:16.1e}{e['sd_c']:16.1e}")
    return res


def tracer(d, fichier, titre):
    maillages, res = d["maillages"], d["resultats"]
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
    ax = ax.ravel()
    for i, n in enumerate(maillages):
        c, L = COULEURS[i], res[n]["L2"]
        k = np.arange(1, len(L["s_bdf"]) + 1)
        ax[0].semilogy(k, L["s_bdf"], "o-", color=c, ms=3, lw=1.5, label=f"$N = {n}$, clichés BDF")
        ax[0].semilogy(k, L["s_c"], "x", color=c, ms=4, label=f"$N = {n}$, continu aux noeuds")
        ax[0].axhline(L["bruits"]["tot"][1], color=c, ls="--", lw=1)
        ax[0].axhline(L["bruits"]["BDF"][1], color=c, ls=":", lw=1)
        for j, norme in ((1, "L2"), (2, "H1")):
            R = res[n][norme]
            dd = np.arange(min(len(R["queue_app"]), 41))
            ax[j].semilogy(dd, R["queue_app"][dd], "-", color=c, lw=1.5,
                           label=f"$N = {n}$ : $d^* = {R['d_app']}$")
            ax[j].axhline(R["bruit_app"], color=c, ls="--", lw=1)
            ax[j].plot(R["d_app"], R["queue_app"][R["d_app"]], "o", color=c, ms=7, mfc="none", mew=1.5)
        dd = np.arange(1, len(L["sin"]) + 1)
        ax[3].semilogy(dd, L["sin"], "o-", color=c, ms=3, lw=1.5, label=f"$N = {n}$, mesuré")
        ax[3].semilogy(dd, np.minimum(L["wedin"][:len(dd)], 1e3), "--", color=c, lw=1, label=f"$N = {n}$, borne de Wedin")
    ax[0].set(xlabel="ordre $i$", ylabel="$\\sigma_i$ (norme $L^2$)", xlim=(0, 40),
              title="Spectre de la base du décodeur (POD des clichés BDF)\n"
                    "tirets : $\\|E_{tot}\\|_2$ (BDF + discrétisation), pointillés : $\\|E_{BDF}\\|_2$ (Weyl)")
    ax[0].legend(fontsize=7, ncol=2)
    for j, norme in ((1, "$L^2$"), (2, "d'énergie ($k = 1$)")):
        ax[j].set(xlabel="nombre de modes $d$ (dont les 2 du plan latent)",
                  ylabel="$\\|(I - P_d)(X - \\bar u)\\|^2$ (pondéré comme la perte)", xlim=(0, 40),
                  title=f"Clichés d'apprentissage projetés, norme {norme}\n"
                        "tirets : erreur de discrétisation $\\|X_N - X_c\\|^2$ ; cercle : $d^*$")
        ax[j].legend(fontsize=8)
    ax[3].set(xlabel="$d$", ylabel="$\\sin\\theta_{max}$", ylim=(1e-6, 2),
              title="Modes de la base contre modes du continu ($L^2$)\nangle principal maximal et borne de Wedin")
    ax[3].legend(fontsize=7, ncol=2)

    hs = np.array([res[n]["h"] for n in maillages])
    ordres = ordres_observes(res, maillages)
    for k, style in (("E[T(t)] Linf (t > 0)", "o-"), ("E[T*]", "s-"), ("sigma[T*]", "^-"), ("E[u] L2 rel.", "d-"),
                     ("sigma[u] L2 rel.", "v--")):
        e = [res[n]["erreurs"][k] for n in maillages]
        ax[4].loglog(hs, e, style, color="0.25" if k.startswith("E[T") else "0.55", ms=6, lw=1.2,
                     label=f"{k} : ordre {ordres[k]:.2f}")
    if "ic_E_Teq" in res[maillages[0]]:
        ax[4].axhline(res[maillages[0]]["ic_E_Teq"], color="k", ls=":", lw=1, label="IC 95 % de la référence, $E[T^*]$")
    ax[4].set(xlabel="$h$", ylabel="|discret - continu|", title="Erreur de discrétisation des moments\n(même quadrature, sans bruit Monte Carlo)")
    ax[4].legend(fontsize=7, loc="upper left")

    ax[5].axis("off")
    lignes = [[f"{n}", f"{res[n]['L2']['weyl']['tot']} / {res[n]['H1']['weyl']['tot']}",
               f"{res[n]['L2']['d_app']} / {res[n]['H1']['d_app']}", f"{res[n]['r']}",
               f"{res[n]['L2']['rel_app']:.1e}"] for n in maillages]
    dec = d.get("decodeurs", {})
    tab = ax[5].table(cellText=lignes, colLabels=["$N$", "Weyl\nL2 / H1", "$d^*$ énergie\nL2 / H1", "$r(N)$",
                                                   "discrét.\nrel. L2"], cellLoc="center",
                      bbox=[0.0, 0.55, 1.0, 0.4] if dec else [0.0, 0.25, 1.0, 0.5])
    tab.set_fontsize(10)
    if dec:                                         # preuve a posteriori : décodeurs à r et à N - 2 modes
        lignes = []
        for n, c in dec.items():
            for cle, e in c.items():
                if cle != "duree":
                    lignes.append([f"{n}", "discret" if cle == "discret" else f"r = {cle}",
                                   f"{e['champ_c'].mean():.1e}", f"{e['E_c']:.1e}",
                                   f"{e['E_N']:.1e}" if "E_N" in e else "—"])
        tab = ax[5].table(cellText=lignes, colLabels=["$N$", "modèle", "champ, contre\nle continu",
                                                       "E[T], contre\nle continu", "E[T], contre\nle discret"],
                          cellLoc="center", bbox=[0.0, 0.0, 1.0, 0.075 * (len(lignes) + 2)])
        tab.auto_set_font_size(False)
        tab.set_fontsize(9)
        for (i, _), cellule in tab.get_celld().items():       # en-tête sur deux lignes : deux fois plus haute
            cellule.set_height(0.075 * (2 if i == 0 else 1))
        ax[5].text(0.5, 0.075 * (len(lignes) + 2) + 0.03, "Preuve : Galerkin sur la variété, r modes contre N - 2\n"
                   "(champ : erreur relative moyenne, 100 matériaux de test)", ha="center", va="bottom",
                   transform=ax[5].transAxes, fontsize=10)
    ax[5].set_title("Ordres retenus (r = d* - 2 : modes corrigés par le décodeur)")
    fig.suptitle(titre)
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Nombre de modes au seuil du bruit et erreur de discrétisation.")
    p.add_argument("--cas", choices=[*CAS, "les_deux"], default="les_deux")
    p.add_argument("--maillages", type=int, nargs="+", default=list(MAILLAGES))
    p.add_argument("--figure", action="store_true", help="refait seulement les figures depuis les .npz")
    p.add_argument("--decodeurs", action="store_true",
                   help="compare, depuis les .npz, les décodeurs à r modes et à N - 2 modes (maillages entraînés)")
    args = p.parse_args()
    for nom, cas in CAS.items():
        if args.cas not in (nom, "les_deux"):
            continue
        f_npz, f_png = RESULTATS / f"modes_{nom}.npz", RESULTATS / f"modes_{nom}.png"
        if args.figure or args.decodeurs:
            d = np.load(f_npz, allow_pickle=True)["d"].item()
        else:
            d = etudier(nom, tuple(args.maillages))
        if args.decodeurs:
            print(f"\n{cas.titre} : le reste n'est-il que du bruit ?")
            for n in d["maillages"]:
                c = comparer_decodeurs(nom, n, d["resultats"][n]["r"])
                if c is None:
                    print(f"  N = {n} : décodeurs absents (main_variete.py --N {n} [--modes {d['resultats'][n]['r']}])")
                else:
                    d.setdefault("decodeurs", {})[n] = c
        if not args.figure:
            np.savez(f_npz, d=np.array(d, dtype=object))
        tracer(d, f_png, f"{cas.titre} — nombre de modes au seuil du bruit et erreur de discrétisation")
        print(f"  {f_png} écrite")
    plt.show()
