"""Coûts hors ligne et en ligne : quand la Liouville réduite sur la variété rapporte-t-elle ?

Deux gains à séparer (partage hors ligne / en ligne : Benner, Gugercin & Willcox, 2015) :
  - la quadrature : une grille déterministe de Q matériaux latents (Q = k^3 = 1000) remplace les 2^20 tirages Monte
    Carlo de la référence, à la même précision sur E[T(t)] (main_liouville_variete.py --quadrature) ; le modèle
    complet en profite autant que le réduit ;
  - la réduction : un réduit plus rapide que le complet par matériau, une fois payé le hors ligne.
Mesures, sur une même machine, à chaud (minimum de 5 répétitions ; la première exécution, qui compile JAX, à part) :
  en ligne, par matériau (trajectoire aux 51 instants et équilibre) :
    complet exact   ChaleurJAX : exponentielle de la matrice dense, O(N^3) par matériau ;
    complet BDF     chaleur/solveurs.transitoire (rtol 1e-6, comme main.py) et l'équilibre, matrices creuses :
                    O(N) par pas ;
    variété         Galerkin sur la variété : EDO latente BDF (tous les matériaux dans une seule EDO), Newton,
                    décodage ; O(N r) par évaluation (le décodeur et sa jacobienne sont en dimension N : pas
                    d'hyper-réduction), A(nu) D en O(N) (trois diagonales) ;
    volumes finis   par nuage (200 x 80 mailles, boîte par nuage) : vitesses aux faces, transport, décodage ;
  hors ligne : clichés BDF de main.py (400 matériaux), SVD, trajectoires exactes d'apprentissage (400 x 102 clichés,
               décompositions denses), entraînement (22 000 itérations) : durée(N) = durée(50) x c_Adam(N) / c_Adam(50),
               c_Adam le coût d'une itération d'Adam mesuré jusqu'à N = 407 (au-delà, les opérateurs denses A et
               B = (-A)^-1 de 400 matériaux dépassent la mémoire : 17 Go à N = 1631), prolongé en N^2 au-delà.
Maillages : N + 1 = 51 x 2^j (interfaces sur des noeuds), N = 50 à 1631. Là où le décodeur entraîné manque : réseau
non entraîné de même taille (64 x 3, dernière couche nulle), plan latent et modes corrigés tirés d'une POD de 16
trajectoires exactes au maillage N, r(N) prolongé en loi de puissance depuis main_modes.py. Le coût d'une évaluation du
champ latent ne dépend pas de l'entraînement, mais leur nombre si : le réseau non entraîné, dont la dynamique est celle
de la POD, en demande 1,8 à 2,3 fois moins au BDF. Le coût de l'EDO latente y est donc ramené au nombre d'évaluations
du réseau entraîné à N = 50 (sur les mêmes matériaux ; ce nombre ne dépend presque pas de N : 1004 et 1029 évaluations
à N = 50 et 101 pour le réseau non entraîné). Newton : tolérance 1e-12 (N / 50)^2, celle de N = 50 à l'échelle de
|A| ~ N^2 (l'arrondi sur g en dépend).
Bilan, à la précision de la référence sur E[T(t)] :
    complet + Monte Carlo : 2^20 c_complet ;   complet + grille : Q c_complet ;   réduit + grille : H + Q c_réduit ;
    seuil de rentabilité n* = H / (c_complet - c_réduit) évaluations, s'il existe (c_réduit < c_complet).

    python main_vitesses.py                          # les deux cas : resultats/vitesses_{cas}.npz et .png
    python main_vitesses.py --cas source --rapide    # essai (N = 50 et 101, dossier temporaire)
    python main_vitesses.py --cas source --figure    # figure seule, depuis le .npz
"""
import argparse
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import matplotlib.pyplot as plt

from chaleur.solveurs_jax import appareil                              # active le float64 de JAX : en premier
import jax
import optax
from chaleur.cas import CAS, M, N, suffixe_maillage
from chaleur.monte_carlo import tirer
from chaleur.solveurs import stationnaire, transitoire
from reduction.liouville import MateriauxLatents, VolumesFinisNuages
from reduction.modeles import RESULTATS, ModeleComplet
from reduction.variete import (Config, Donnees, GalerkinVariete, Lots, VarieteConditionnee, charger,
                               trajectoires_exactes)

MAILLAGES = (50, 101, 203, 407, 815, 1631)          # N + 1 = 51 x 2^j
N_ADAM_MAX = 407                                    # itération d'Adam mesurée jusque-là
T51 = np.linspace(0, 1, 51)
Q_GRILLE, N_MC = 1000, 2**20
COULEURS = {"complet exact": "0.2", "complet BDF": "0.55", "variété": "#f47230", "volumes finis": "#257de0"}


def chrono(f, repetitions=5):
    """(minimum de `repetitions` exécutions à chaud, durée de la première, qui compile JAX). Le minimum, pas la
    médiane : le bruit d'une machine partagée ne fait qu'allonger les durées."""
    t0 = time.perf_counter()
    f()
    premiere = time.perf_counter() - t0
    durees = []
    for _ in range(repetitions):
        t0 = time.perf_counter()
        f()
        durees.append(time.perf_counter() - t0)
    return float(np.min(durees)), premiere


def modes_prolonges(nom):
    """r(N) de main_modes.py (resultats/modes_<cas>.npz) aux maillages mesurés, prolongé ailleurs en loi de puissance."""
    res = np.load(RESULTATS / f"modes_{nom}.npz", allow_pickle=True)["d"].item()["resultats"]
    n, r = np.array(sorted(res)), np.array([max(res[k]["r"], 1) for k in sorted(res)])
    pente, ordonnee = np.polyfit(np.log(n), np.log(r), 1) if np.ptp(r) else (0.0, np.log(r[0]))
    mesures = dict(zip(n.tolist(), r.tolist()))
    return (lambda N_: mesures.get(N_, int(min(N_ - 2, max(1, round(np.exp(ordonnee) * N_**pente)))))), mesures, pente


def variete(nom, n, r, graine=0):
    """(GalerkinVariete, entraîné ?) : le décodeur entraîné à r modes s'il existe à ce maillage, sinon un réseau non
    entraîné de même taille sur la POD de 16 trajectoires exactes (seul le coût compte)."""
    f = RESULTATS / f"variete_{nom}_complete_r{r}{suffixe_maillage(n)}.pkl"
    if f.exists():
        v, _, _ = charger(f)
        return GalerkinVariete(v, f"r = {r}"), True
    pb = CAS[nom].probleme(n)
    U, U_eq = trajectoires_exactes(pb, tirer([CAS[nom].loi] * M, 16, graine), T51)
    X = np.concatenate([U, U_eq[:, None]], axis=1).reshape(-1, n)
    ubar = X.mean(axis=0)
    Vt = np.linalg.svd(X - ubar, full_matrices=False)[2]
    v = VarieteConditionnee.depuis_pod(SimpleNamespace(ubar=ubar, modes=Vt[:2 + r].T), nom, X, modes=r)
    v.theta = v.init(jax.random.PRNGKey(graine))
    return GalerkinVariete(v, f"r = {r}, non entraîné"), False


def en_ligne(nom, n, r, rapide, nfev_ref=None):
    """Coûts par matériau (s) des solveurs en ligne, et détails. nfev_ref : évaluations du champ latent du réseau
    entraîné (mêmes matériaux), auxquelles est ramené le coût de l'EDO latente d'un réseau non entraîné."""
    cas, pb = CAS[nom], CAS[nom].probleme(n)
    Qc, Qb, Qv, Qf = (4, 2, 16, 2) if rapide else (8, 4, 64, 4)
    nus = tirer([cas.loi] * M, Qv, 1)
    c, d = {}, {}
    complet = ModeleComplet(nom, paquet=Qc, N=n)
    m, p = chrono(lambda: complet.resoudre(nus[:Qc], T51))
    c["complet exact"], d["complet exact, compilation"] = m / Qc, p
    m, _ = chrono(lambda: [(transitoire(pb, nu, T51), stationnaire(pb, nu)) for nu in nus[:Qb]])
    c["complet BDF"] = m / Qb
    gal, entraine = variete(nom, n, r)
    d["entraîné"] = entraine
    tol = 1e-12 * max(1.0, (n / 50)**2)
    m_edo, p = chrono(lambda: gal.trajectoires_latentes(nus, T51))
    d["évaluations du champ"] = gal.evaluations[0]
    Z = gal.trajectoires_latentes(nus, T51)

    def equilibres_decodage():
        Zs = gal.equilibres_latents(nus, z_init=Z[:, -1], tol=tol)
        return gal.decoder(Z, nus), gal.decoder(Zs[:, None], nus)

    m_reste, _ = chrono(equilibres_decodage)
    facteur = 1.0 if entraine or nfev_ref is None else nfev_ref / d["évaluations du champ"]
    c["variété"] = (m_edo * facteur + m_reste) / Qv
    d["variété, compilation"], d["facteur d'évaluations"] = p, facteur
    d["variété, EDO latente mesurée"], d["variété, équilibres et décodage"] = m_edo / Qv, m_reste / Qv
    # volumes finis par nuage, et le coût d'une vitesse et d'un décodage en un point
    mat = MateriauxLatents(nus[:Qf])
    Z = gal.trajectoires_latentes(mat.nus, T51)
    Zs = gal.equilibres_latents(mat.nus, z_init=Z[:, -1], tol=tol)
    vf = VolumesFinisNuages(200, 80, boite="nuage")
    sortie = {}
    m, _ = chrono(lambda: sortie.update(s=vf.transporter(gal, mat, T51, chemins=Z, equilibres=Zs)), repetitions=1)
    c["volumes finis"] = m / Qf
    d["pas des volumes finis"] = sortie["s"].extra["pas_nuages"]
    pts = np.repeat(Z[:, :1], 4096, axis=1) + np.random.default_rng(0).normal(scale=0.1, size=(Qf, 4096, 2))
    d["vitesse par point"] = chrono(lambda: gal.vitesse_materiaux(pts, mat.nus), repetitions=1)[0] / pts[..., 0].size
    d["décodage par point"] = chrono(lambda: gal.decoder(pts, mat.nus), repetitions=1)[0] / pts[..., 0].size
    return c, d


def iteration_adam(nom, n, r):
    """Durée d'une itération d'Adam (lot de 32 matériaux x 64 clichés, perte complète) au maillage n, sur un jeu de
    40 matériaux (le coût d'une itération ne dépend que du lot)."""
    cfg = Config(modes=r)
    gal, _ = variete(nom, n, r)
    v = gal.v
    app = Donnees(CAS[nom].probleme(n), tirer([CAS[nom].loi] * M, 40, 2), cfg.n_temps, v.normaliser)
    lots = Lots(v, app, cfg.perte, cfg.lot_instants)
    opt = optax.adam(1e-4)

    @jax.jit
    def pas(theta, etat, cle, tableaux):
        c1, c2 = jax.random.split(cle)
        I = lots.materiaux(c1, cfg.lot_materiaux)
        J, echelle = lots.instants(c2, I)
        (perte, _), g = jax.value_and_grad(lots.perte, has_aux=True)(theta, I, J, echelle, tableaux)
        maj, etat = opt.update(g, etat, theta)
        return optax.apply_updates(theta, maj), etat, perte

    etat = [v.theta, opt.init(v.theta), jax.random.PRNGKey(0)]

    def dix():
        for _ in range(10):
            etat[2], sous = jax.random.split(etat[2])
            etat[0], etat[1], perte = pas(etat[0], etat[1], sous, lots.tableaux)
        perte.block_until_ready()

    return chrono(dix)[0] / 10


def hors_ligne(nom, n, r, c_bdf, adam, duree_50):
    """Coûts hors ligne (s) au maillage n."""
    pb = CAS[nom].probleme(n)
    H = {"clichés BDF de main.py (400)": 400 * c_bdf}
    X = np.random.default_rng(0).normal(size=(400 * 51, n))
    H["SVD de la POD"] = chrono(lambda: np.linalg.svd(X, full_matrices=False), repetitions=1)[0]
    s2 = (np.arange(101) / 100)**2
    nus = tirer([CAS[nom].loi] * M, 4, 3)
    H["trajectoires exactes (400 x 102)"] = chrono(lambda: trajectoires_exactes(pb, nus, s2), repetitions=1)[0] / 4 * 400
    H["entraînement (22 000 itérations)"] = duree_50 * adam[n] / adam[50]
    return H


def etudier(nom, maillages, rapide):
    r_de, r_mesures, pente = modes_prolonges(nom)
    print(f"\n{CAS[nom].titre} — {appareil()} ; r(N) de main_modes.py : {r_mesures}, prolongé en N^{pente:.2f}")
    f50 = RESULTATS / f"variete_{nom}_complete_r{r_de(50)}.pkl"
    duree_50 = float(charger(f50)[2]["historique"]["duree"])
    ref = np.load(RESULTATS / f"reference_{nom}.npz")
    eps = float((1.96 * ref["sd_T"][1:] / np.sqrt(int(ref["n_ref"]))).max())
    res, adam, nfev_ref = {}, {}, None
    for n in maillages:
        r = r_de(n)
        debut = time.perf_counter()
        if n <= N_ADAM_MAX:
            adam[n] = iteration_adam(nom, n, r)
        else:                                                           # O(N^2) : normes denses de la perte
            n0 = max(k for k in adam)
            adam[n] = adam[n0] * (n / n0)**2
        c, d = en_ligne(nom, n, r, rapide, nfev_ref)
        if d["entraîné"] and nfev_ref is None:
            nfev_ref = d["évaluations du champ"]
        H = hors_ligne(nom, n, r, c["complet BDF"], adam, duree_50)
        meilleur = min(c["complet exact"], c["complet BDF"])
        res[n] = dict(r=r, en_ligne=c, details=d, hors_ligne=H, adam=adam[n], adam_mesure=n <= N_ADAM_MAX,
                      seuil={k: (sum(H.values()) / (meilleur - c[k]) if c[k] < meilleur else np.inf)
                             for k in ("variété", "volumes finis")})
        print(f"  N = {n} (r = {r}{', réseau entraîné' if d['entraîné'] else ', réseau non entraîné'} ; "
              f"{d['évaluations du champ']} évaluations du champ, facteur {d["facteur d'évaluations"]:.2f}) : en ligne par "
              f"matériau : " + ", ".join(f"{k} {v:.2e} s" for k, v in c.items())
              + f" ; hors ligne {sum(H.values()):.0f} s (" + ", ".join(f"{k} {v:.0f}" for k, v in H.items())
              + f") ; seuil de rentabilité : variété {res[n]['seuil']['variété']:.1e}, volumes finis "
              f"{res[n]['seuil']['volumes finis']:.1e} évaluations ; {time.perf_counter() - debut:.0f} s")
    # maillage de croisement : c_variété = min(c_complet) (interpolation log-log)
    ns = np.array(maillages, dtype=float)
    ecart = np.log([res[n]["en_ligne"]["variété"] / min(res[n]["en_ligne"]["complet exact"],
                                                          res[n]["en_ligne"]["complet BDF"]) for n in maillages])
    croisement = None
    for i in range(len(ns) - 1):
        if ecart[i] > 0 >= ecart[i + 1]:
            croisement = float(np.exp(np.interp(0, [ecart[i + 1], ecart[i]], np.log([ns[i + 1], ns[i]]))))
    return dict(nom=nom, maillages=list(maillages), resultats=res, eps=eps, n_mc=N_MC, Q=Q_GRILLE,
                croisement=croisement, r_mesures=r_mesures, pente_r=pente, appareil=appareil(), duree_50=duree_50)


def tracer(d, fichier, titre):
    res, ns = d["resultats"], d["maillages"]
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.6))
    for k, c in COULEURS.items():
        y = [res[n]["en_ligne"][k] for n in ns]
        pente = np.polyfit(np.log(ns[-3:]), np.log(y[-3:]), 1)[0] if len(ns) >= 3 else np.nan
        ax[0].loglog(ns, y, "o-", color=c, lw=1.5, ms=5, label=f"{k} (pente {pente:.1f})")
    ax[0].set(xlabel="$N$", ylabel="secondes par matériau", title="En ligne : un matériau (51 instants et équilibre)")
    ax[0].legend(fontsize=8)
    cles = list(res[ns[0]]["hors_ligne"])
    gris = plt.cm.Greys(np.linspace(0.35, 0.85, len(cles)))
    bas = np.zeros(len(ns))
    for k, g in zip(cles, gris):
        y = np.array([res[n]["hors_ligne"][k] for n in ns])
        ax[1].bar(range(len(ns)), y, bottom=bas, color=g, edgecolor="white", lw=1, label=k)
        bas += y
    ax[1].set_yscale("log")
    ax[1].set(xticks=range(len(ns)), xticklabels=[str(n) for n in ns], xlabel="$N$", ylabel="secondes",
              title="Hors ligne (entraînement prolongé en $N^2$ au-delà de N = 407)")
    ax[1].legend(fontsize=8)
    n_eval = np.logspace(0, 7, 200)
    for n, ls in ((ns[0], "-"), (ns[-1], "--")):
        c, H = res[n]["en_ligne"], sum(res[n]["hors_ligne"].values())
        ax[2].loglog(n_eval, n_eval * min(c["complet exact"], c["complet BDF"]), ls, color="0.3", lw=1.5,
                     label=f"N = {n} : complet (le plus rapide)")
        ax[2].loglog(n_eval, H + n_eval * c["variété"], ls, color=COULEURS["variété"], lw=1.5,
                     label=f"N = {n} : variété (hors ligne + en ligne)")
    ax[2].axvline(d["Q"], color="k", ls=":", lw=1)
    ax[2].axvline(d["n_mc"], color="k", ls=":", lw=1)
    ax[2].text(d["Q"], ax[2].get_ylim()[1], " grille Q = 1000", va="top", fontsize=8)
    ax[2].text(d["n_mc"], ax[2].get_ylim()[1], " MC 2^20", va="top", fontsize=8)
    ax[2].set(xlabel="nombre d'évaluations (matériaux)", ylabel="secondes", title="Coût total contre nombre d'évaluations")
    ax[2].legend(fontsize=8, loc="lower right")
    fig.suptitle(titre)
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Coûts hors ligne et en ligne, seuil de rentabilité de la réduction.")
    p.add_argument("--cas", choices=[*CAS, "les_deux"], default="les_deux")
    p.add_argument("--maillages", type=int, nargs="+", default=list(MAILLAGES))
    p.add_argument("--rapide", action="store_true", help="essai : N = 50 et 101, moins de matériaux")
    p.add_argument("--sortie", type=Path, help="dossier des sorties (défaut : resultats ; temporaire avec --rapide)")
    p.add_argument("--figure", action="store_true", help="refait seulement les figures depuis les .npz")
    args = p.parse_args()
    sortie = args.sortie or (Path(tempfile.mkdtemp(prefix="vitesses_")) if args.rapide else RESULTATS)
    sortie.mkdir(parents=True, exist_ok=True)
    maillages = (50, 101) if args.rapide else tuple(args.maillages)
    for nom, cas in CAS.items():
        if args.cas not in (nom, "les_deux"):
            continue
        f_npz, f_png = sortie / f"vitesses_{nom}.npz", sortie / f"vitesses_{nom}.png"
        if args.figure:
            d = np.load(f_npz, allow_pickle=True)["d"].item()
        else:
            d = etudier(nom, maillages, args.rapide)
            np.savez(f_npz, d=np.array(d, dtype=object))
        tracer(d, f_png, f"{cas.titre} — coûts hors ligne et en ligne ({d['appareil']})")
        print(f"  {f_png} écrite")
