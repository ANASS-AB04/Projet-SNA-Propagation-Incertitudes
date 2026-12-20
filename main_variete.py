"""Encodeur-décodeur non linéaire conditionné par le matériau, puis Galerkin sur la variété : entraînement, erreurs sur
les matériaux de test, borne a posteriori, Liouville réduite contre le Monte Carlo de référence.

    python main_variete.py --cas conductivite                   # entraîne (ou charge) les 3 décodeurs, puis évalue
    python main_variete.py --cas source --pertes complete        # une seule perte
    python main_variete.py --cas conductivite --reentrainer     # réentraîne même si les .pkl existent
    python main_variete.py --cas conductivite --rapide          # essai de bout en bout, dans un dossier temporaire
    python main_variete.py --cas source --figure                # figure seule, depuis le .npz
    python main_variete.py --cas source --N 74 --modes 6 --pertes complete   # autre maillage, correction sur 6 modes

Prérequis : main.py (POD), main_reference.py (référence à 2^20 tirages) ; main_pinn.py pour la ligne PINN (facultative).
Décodeur, perte et Galerkin : reduction/variete.py (vérifiés par validation/valid_variete.py) ; choix et calculs :
docs/reduction_non_lineaire.md. Mêmes matériaux de test (n° 400 à 499 de main.py) et mêmes nœuds QMC pour toutes les
lignes :

    POD (d_nu = 2)                  le réduit de main_liouville.py : POD, matériau réduit, Galerkin
    POD (nu entier)                 même plan latent, matériau entier : la variété plate (N = 0)
    variété, perte l2 / énergie / complète   décodeur conditionné, Galerkin sur la variété
    PINN                            réseau u(x, t; nu) de main_pinn.py, sans plan latent (Liouville seulement)

Écrit resultats/variete_{cas}_{perte}.pkl (décodeurs entraînés), variete_{cas}.npz et variete_{cas}.png ; suffixes
_r<r> (correction sur les r premiers modes du complément, --modes) et _N<N> (maillage, --N : main.py --N et
main_reference.py --N d'abord).
"""
import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from chaleur.solveurs_jax import appareil                              # float64 de JAX : en premier
import jax

from chaleur.cas import CAS, M, N, avertir_maillage, suffixe_maillage, temperature_moyenne
from chaleur.monte_carlo import tirer
from main_liouville_pinn import tableau
from reduction.liouville import Caracteristiques, ErreursReference, GalerkinPOD, MateriauxLatents
from reduction.modeles import ModeleComplet, ModelePINN, ModelePOD, RESULTATS
from reduction.pinn import loi_jax
from reduction.variete import (PERTES, Config, Donnees, GalerkinVariete, VarieteConditionnee, charger, entrainer,
                               perte_jeu, sauver, trajectoires_exactes)

N_APP_MAIN = 400                                       # matériaux d'apprentissage de main.py (la POD) ; puis 100 de test
# Couleur : le modèle (gris : complet, bleu : POD, vert d'eau : variété, orange : PINN) ; trait : la variante.
# Palette vérifiée pour les daltonismes (protan, deutan, tritan) : bleu et orange des autres figures du projet.
BLEU, ORANGE, VERT = "#1f77b4", "#ff7f0e", "#00b894"
STYLES = {"complet": dict(color="0.15", ls="-", lw=1.0),
          "pod": dict(color=BLEU, ls="-", lw=1.5),
          "pod_nu": dict(color=BLEU, ls="--", lw=1.5),
          "variete_l2": dict(color=VERT, ls=":", lw=1.8),
          "variete_energie": dict(color=VERT, ls="-.", lw=1.5),
          "variete_complete": dict(color=VERT, ls="-", lw=2.0),
          "pinn": dict(color=ORANGE, ls="-", lw=1.5)}
NOMS = {"complet": "complet, caractéristiques", "pod": "POD (d_ν = 2) + Galerkin", "pod_nu": "POD (ν entier) + Galerkin",
        "variete_l2": "variété (perte L2) + Galerkin", "variete_energie": "variété (perte énergie) + Galerkin",
        "variete_complete": "variété (perte complète) + Galerkin", "pinn": "PINN"}


def configuration(args, perte):
    cfg = Config(perte=perte, n_app=args.n_app, modes=args.modes)
    if args.rapide:
        cfg.adam, cfg.lbfgs, cfg.suivi, cfg.n_temps, cfg.lot_lbfgs, cfg.n_app = 200, 20, 20, 20, 16, min(args.n_app, 40)
    if args.adam is not None:
        cfg.adam = args.adam
    if args.lbfgs is not None:
        cfg.lbfgs = args.lbfgs
    return cfg


def materiaux(nom, n_app, n_test, n=N):
    """Apprentissage : les n_app premiers matériaux de main.py (au-delà de 400 : tirages neufs, graine 30 000) ;
    test : les matériaux n° 400 à 400 + n_test - 1 de main.py, jamais vus par la POD ni par le réseau. Les tirages de
    main.py ne dépendent pas du maillage n."""
    d = np.load(RESULTATS / f"monte_carlo_{nom}{suffixe_maillage(n)}.npz")
    app = d["nu"][:min(n_app, N_APP_MAIN)]
    if n_app > N_APP_MAIN:
        app = np.concatenate([app, tirer([CAS[nom].loi] * M, n_app - N_APP_MAIN, 30_000)])
    return app, d["nu"][N_APP_MAIN:N_APP_MAIN + n_test]


def decodeurs(nom, args, sortie, suffixe, pod, app, suivi):
    """Décodeur entraîné de chaque perte : chargé s'il existe (et si la POD n'a pas changé), sinon entraîné."""
    res = {}
    for perte in args.pertes:
        f = sortie / f"variete_{nom}_{perte}{suffixe}.pkl"
        if f.exists() and not args.reentrainer:
            v, cfg, d = charger(f)
            if not (np.allclose(d["ubar"], pod.ubar) and np.allclose(np.abs(d["V"]), np.abs(pod.modes[:, :2]))):
                raise RuntimeError(f"{f.name} : POD différente de celle de main.py ; relancer avec --reentrainer")
            if cfg.modes != args.modes:
                raise RuntimeError(f"{f.name} : {cfg.modes} modes de correction, {args.modes} demandés")
            hist = d["historique"]
            print(f"  {perte:9s} : chargé ({f.name} : Adam {cfg.adam} + L-BFGS {cfg.lbfgs}, itération retenue "
                  f"{hist['meilleure_iteration']}, entraîné en {hist['duree']:.0f} s sur {d['appareil']})")
        else:
            cfg = configuration(args, perte)
            v = VarieteConditionnee.depuis_pod(pod, nom, app.X, modes=cfg.modes, largeur=cfg.largeur,
                                               profondeur=cfg.profondeur)
            v.theta, hist = entrainer(v, app, suivi, cfg)
            sauver(f, v, v.theta, cfg, hist)
        res[perte] = (v, cfg, hist)
    return res


def erreurs(U, Us, V, Vs):
    """Erreurs de (V, Vs) contre la solution exacte (U, Us) : relative L2 par matériau et par instant, max_t |dT| et
    |dT*| par matériau (T = h sum u_i)."""
    rel = np.linalg.norm(V - U, axis=-1) / np.linalg.norm(U, axis=-1)
    rel_s = np.linalg.norm(Vs - Us, axis=-1) / np.linalg.norm(Us, axis=-1)
    dT = np.abs(temperature_moyenne(V) - temperature_moyenne(U)).max(axis=-1)
    dTs = np.abs(temperature_moyenne(Vs) - temperature_moyenne(Us))
    return dict(traj=rel, eq=rel_s, dT=dT, dTs=dTs)


def evaluer_test(nom, pod, pod2, pod3, plate, gals, nus, t, n_temps, n_s):
    """Projection et Galerkin sur les matériaux de test, perte complète, borne a posteriori et Céa."""
    pb = CAS[nom].probleme(len(pod.ubar))
    U, Us = trajectoires_exactes(pb, nus, t)
    test = Donnees(pb, nus, n_temps, plate.v.normaliser)
    p_pod = perte_jeu(plate.v, plate.v.theta, test, "complete")[0]
    proj_pod = erreurs(U, Us, pod.decoder(pod.encoder(U)), pod.decoder(pod.encoder(Us)))
    lignes = {"pod": dict(projection=proj_pod, galerkin=erreurs(U, Us, *pod2.resoudre(nus, t)), perte=1.0),
              "pod_nu": dict(projection=proj_pod, galerkin=erreurs(U, Us, *pod3.resoudre(nus, t)), perte=1.0)}
    for cle, gal in [("pod_nu", plate), *gals.items()]:
        debut = time.perf_counter()
        v = gal.v
        if cle != "pod_nu":
            Ug, Ugs = gal.resoudre(nus, t)
            lignes[cle] = dict(projection=erreurs(U, Us, v.decoder(v.encoder(U), nus), v.decoder(v.encoder(Us), nus)),
                               galerkin=erreurs(U, Us, Ug, Ugs),
                               perte=perte_jeu(v, v.theta, test, "complete")[0] / p_pod)
        tb, gauche, droite = gal.borne_a_posteriori(nus, n_s)
        galerkin, projection = gal.minimum_global(nus)
        lignes[cle].update(borne_vraie=bool((gauche <= droite * (1 + 1e-6)).all()),
                           erreur_st=np.sqrt(gauche[:, -1]), borne_st=np.sqrt(droite[:, -1]),
                           cea=galerkin / projection, duree=time.perf_counter() - debut)
    return lignes, p_pod


def tableau_test(lignes, p_pod, n):
    def mm(a):
        return f"{a.mean():.1e} / {a.max():.1e}"
    print(f"\nMatériaux de test ({n}, jamais vus) : erreur relative L2 par matériau et par instant, moyenne / max ; "
          f"T = h sum u_i ; perte complète de la POD : {p_pod:.3e}")
    entetes = ["projection, traj.", "projection, équil.", "Galerkin, traj.", "Galerkin, équil.", "max_t |ΔT|", "|ΔT*|"]
    print(f"  {'':38s}" + "".join(f"{e:>20s}" for e in entetes) + f"{'perte / POD':>13s}{'borne : effic.':>20s}")
    for k, l in lignes.items():
        p, g = l["projection"], l["galerkin"]
        borne = (f"{'oui' if l['borne_vraie'] else 'NON'} {np.mean(l['borne_st'] / l['erreur_st']):.1f} / "
                 f"{np.max(l['borne_st'] / l['erreur_st']):.1f}") if "borne_st" in l else "—"
        print(f"  {NOMS[k]:38s}" + "".join(f"{mm(a):>20s}" for a in (p["traj"], p["eq"], g["traj"], g["eq"], g["dT"],
                                                                        g["dTs"]))
              + f"{l['perte']:13.2e}{borne:>20s}")
    print("  (borne a posteriori, vraie pour chaque matériau et à chaque instant : oui / NON ; efficacité à t = 1, "
          "moyenne / max, de [|e(0)|^2 + int |r|_E*^2]^1/2 / [|e(1)|^2 + int |e|_E^2]^1/2)")
    for k, l in lignes.items():
        if "cea" in l:
            echecs = int((l["cea"] > 1 + 1e-8).sum())
            print(f"  Céa, {NOMS[k]:36s} : |D(z*) - u*|_E / |D(E u*) - u*|_E max {l['cea'].max():.4f} ; "
                  f"{echecs} matériau(x) où l'équilibre de Galerkin n'est pas le minimum global ({l['duree']:.0f} s)")


def propager(nom, mat, t, pod2, pod3, gals, pinn):
    car = Caracteristiques()
    modeles = {"complet": ModeleComplet(nom, N=len(pod2.ubar)), "pod": GalerkinPOD(pod2), "pod_nu": GalerkinPOD(pod3),
               **gals}
    if pinn is not None:
        modeles["pinn"] = pinn
    res = {k: car.propager(m, mat, t, NOMS[k]) for k, m in modeles.items()}
    diag = {}
    for k, gal in gals.items():
        Zs = gal.latents[1]
        diag[k] = dict(stabilite=float(gal.stabilite(mat.nus, Zs).max()), residu=gal.residu_equilibre,
                       evaluations=gal.evaluations)
    return res, diag


def latents(nom, pod, pod3, gal, nus, t, choix):
    """Plan latent pour la figure : E(u(t)) exacte, Galerkin POD (nu entier) et Galerkin sur la variété, tous dans
    les coordonnées de la POD locale (un décodeur entraîné ailleurs garde ses modes, dont le signe peut différer)."""
    pb = CAS[nom].probleme(len(pod.ubar))
    nus = nus[choix]
    U, Us = trajectoires_exactes(pb, nus, t)
    Zv, Zvs = gal.trajectoires_latentes(nus, t), gal.equilibres_latents(nus)
    return dict(exacte=pod.encoder(U), exacte_eq=pod.encoder(Us),
                pod_nu=pod3.trajectoires_latentes(nus, t), pod_nu_eq=pod3.equilibres_latents(nus),
                variete=pod.encoder(gal.decoder(Zv, nus)), variete_eq=pod.encoder(gal.decoder(Zvs, nus)))


def tracer(d, fichier, titre):
    """Figure 2 x 3 : apprentissage ; erreur de Galerkin selon t ; E[T(t)] contre la référence ; quantiles de T* ;
    plan latent ; borne a posteriori."""
    t, ref = d["t"], d["ref"]
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))

    a = ax[0, 0]                                                      # apprentissage
    for perte, h in d["historiques"].items():
        k = f"variete_{perte}"
        it = np.asarray(h["iteration"])
        a.semilogy(it, np.asarray(h["suivi_complete"]) / h["pod"]["suivi_complete"], **STYLES[k])
        j = int(np.searchsorted(it, h["meilleure_iteration"]))
        if 0 < h["meilleure_iteration"] and j < len(it):
            a.plot(it[j], h["suivi_complete"][j] / h["pod"]["suivi_complete"], "o", ms=8, color=VERT, mec="white",
                   mew=1.5, zorder=3)
        a.axvline(d["configs"][perte]["adam"], color="0.6", lw=0.6, ls=":")
    a.axhline(1, color="0.6", lw=0.6)
    a.set(xlabel="itération (Adam, puis L-BFGS après le trait pointillé)", ylabel="perte complète / POD",
          title="Apprentissage : perte complète sur les matériaux de suivi\n(rond : paramètres retenus)")

    a = ax[0, 1]                                                      # erreur de Galerkin selon t
    for k, e in d["erreur_t"].items():
        a.semilogy(t, e, label=NOMS[k], **STYLES[k])
    a.set(xlabel="$t$", ylabel="erreur relative $L^2$ moyenne",
          title=f"Galerkin sur les {d['n_test']} matériaux de test")

    a = ax[0, 2]                                                      # E[T(t)] contre la référence
    for k in d["cles"]:
        a.semilogy(t[1:], np.abs(d["E_T"][k] - ref["E_T"])[1:], **STYLES[k])
    a.semilogy(t[1:], ref["ic_E_T"][1:], color="0.82", lw=5, zorder=0, solid_capstyle="butt")
    a.text(0.98, 0.03, "bande grise : IC 95 % de la référence ($2^{20}$ tirages)", transform=a.transAxes, ha="right",
           va="bottom", fontsize=8, color="0.3")
    a.set(xlabel="$t$", ylabel="$|E[T(t)] - E_{réf}[T(t)]|$",
          title=f"Liouville réduite, $Q = 2^{{{d['q']}}}$ nœuds QMC : moyenne de $T(t)$")

    a = ax[1, 0]                                                      # quantiles de T*
    p = (np.arange(len(ref["Q_Teq"])) + 0.5) / len(ref["Q_Teq"])
    L, Q = len(p), 2 ** d["q"]
    atomes = np.arange(L // Q // 2, L, L // Q)
    atomes = atomes[(p[atomes] >= 0.01) & (p[atomes] <= 0.99)]
    for k in d["cles"]:
        if k != "complet":
            a.plot(p[atomes], ((d["Q_Teq"][k] - d["Q_Teq"]["complet"]) / ref["sd_Teq"])[atomes], **STYLES[k])
    a.axhline(0, color="0.6", lw=0.6)
    a.plot(p[atomes], ((d["Q_Teq"]["complet"] - ref["Q_Teq"]) / ref["sd_Teq"])[atomes], color="0.75", lw=0.8, zorder=0)
    a.text(0.02, 0.03, "gris clair : complet − référence (quadrature QMC)", transform=a.transAxes, fontsize=8,
           color="0.3")
    a.set(xlabel="niveau $p$", ylabel="$(F^{-1}(p) - F^{-1}_{complet}(p)) / \\sigma_{réf}$",
          title="Loi de $T^*$ : écart des quantiles au complet\naux mêmes nœuds ($1\\,\\% \\leq p \\leq 99\\,\\%$)")

    a = ax[1, 1]                                                      # plan latent
    z = d["latents"]
    for i in range(len(z["exacte"])):
        a.plot(*z["exacte"][i].T, color="0.15", lw=2.2, alpha=0.35)
        a.plot(*z["pod_nu"][i].T, **STYLES["pod_nu"])
        a.plot(*z["variete"][i].T, **{**STYLES["variete_complete"], "lw": 1.3})
        a.plot(*z["exacte_eq"][i], "o", ms=9, color="0.15", alpha=0.35, mew=0)
        a.plot(*z["pod_nu_eq"][i], "x", ms=8, color=BLEU, mew=1.5)
        a.plot(*z["variete_eq"][i], "+", ms=10, color=VERT, mew=1.8)
    a.plot(*z["exacte"][0][0], "s", ms=8, color="0.15", mec="white", mew=1.5, zorder=3)
    a.set(xlabel="$z_1$", ylabel="$z_2$",
          title=f"Plan latent, {len(z['exacte'])} matériaux de test : $E(u(t))$ exacte (gris épais),\n"
                "Galerkin POD (tirets, × : $z^*$), Galerkin variété (trait, + : $z^*$) ; carré : $z_0$")

    a = ax[1, 2]                                                      # borne a posteriori
    for k in ("pod_nu", "variete_complete"):
        if k in d["bornes"]:
            b = d["bornes"][k]
            a.loglog(b["erreur_st"], b["borne_st"], "o", ms=5, color=STYLES[k]["color"], alpha=0.75, mew=0)
    toutes = np.concatenate([np.concatenate([b["erreur_st"], b["borne_st"]]) for b in d["bornes"].values()])
    lim = np.array([toutes.min() / 1.5, toutes.max() * 1.5])
    a.loglog(lim, lim, color="0.6", lw=0.8)
    a.set(xlim=lim, ylim=lim, xlabel="erreur $(|e(1)|_h^2 + \\int_0^1 |e|_E^2\\,dt)^{1/2}$",
          ylabel="borne $(|e(0)|_h^2 + \\int_0^1 |r|_{E^*}^2\\,dt)^{1/2}$",
          title="Borne a posteriori (chaque point : un matériau de test)\nau-dessus de la diagonale : borne vraie")
    for a in ax.flat:
        a.grid(alpha=0.3, which="both", lw=0.4)
    poignees = [plt.Line2D([], [], **STYLES[k]) for k in STYLES if k in d["cles"]]
    fig.legend(poignees, [NOMS[k] for k in STYLES if k in d["cles"]], loc="lower center", ncol=4, fontsize=9,
               frameon=False)
    fig.suptitle(titre)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(fichier, dpi=150)
    plt.close(fig)


def titre_figure(cas, d):
    maillage = f", $N = {d['N']}$" if d.get("N", N) != N else ""
    modes = f", correction sur {d['modes']} modes" if d.get("modes", 0) else ""
    return (f"{cas.titre}{maillage} — encodeur-décodeur conditionné par le matériau ($d_u = 2${modes}) et Galerkin sur "
            f"la variété ; Liouville contre le Monte Carlo à $2^{{20}}$ tirages")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Variété conditionnée par le matériau + Galerkin, contre la POD et le PINN.")
    p.add_argument("--cas", choices=list(CAS), required=True)
    p.add_argument("--pertes", nargs="+", choices=PERTES, default=list(PERTES))
    p.add_argument("--q", type=int, default=8, help="log2 du nombre de nœuds QMC (défaut 8 : 256 matériaux)")
    p.add_argument("--graine", type=int, default=0, help="graine du brouillage de Sobol")
    p.add_argument("--n-app", type=int, default=N_APP_MAIN, help="matériaux d'apprentissage du réseau (défaut 400)")
    p.add_argument("--N", type=int, default=N, help=f"noeuds intérieurs (défaut {N}) ; N + 1 multiple de {M} conseillé")
    p.add_argument("--modes", type=int, default=0,
                   help="modes de correction r (les r premiers modes POD après le plan latent ; défaut 0 : tous)")
    p.add_argument("--adam", type=int, help="itérations d'Adam (défaut : Config)")
    p.add_argument("--lbfgs", type=int, help="itérations de L-BFGS (défaut : Config)")
    p.add_argument("--reentrainer", action="store_true", help="réentraîne même si les .pkl existent")
    p.add_argument("--entrainer-seulement", action="store_true",
                   help="entraîne et enregistre les décodeurs, sans évaluation (entraînements parallèles sur PlaFRIM)")
    p.add_argument("--rapide", action="store_true", help="essai de bout en bout : peu d'itérations et de matériaux")
    p.add_argument("--sortie", type=Path, help="dossier des sorties (défaut : resultats ; temporaire avec --rapide)")
    p.add_argument("--figure", action="store_true", help="refait seulement la figure depuis le .npz existant")
    args = p.parse_args()
    nom, cas = args.cas, CAS[args.cas]
    sortie = args.sortie or (Path(tempfile.mkdtemp(prefix="variete_rapide_")) if args.rapide else RESULTATS)
    sortie.mkdir(parents=True, exist_ok=True)
    suffixe = (("_rapide" if args.rapide else "") + (f"_app{args.n_app}" if args.n_app != N_APP_MAIN else "")
               + (f"_r{args.modes}" if args.modes else "") + suffixe_maillage(args.N))
    f_npz, f_png = sortie / f"variete_{nom}{suffixe}.npz", sortie / f"variete_{nom}{suffixe}.png"
    if args.figure:
        d = np.load(f_npz, allow_pickle=True)["d"].item()
        tracer(d, f_png, titre_figure(cas, d))
        print(f"{f_png} redessinée")
        raise SystemExit
    debut = time.perf_counter()
    print(f"{cas.titre} (N = {args.N}) — {appareil()} ; sorties : {sortie}")
    if avertir_maillage(args.N):
        print(avertir_maillage(args.N))
    n_test, n_suivi, n_s = (10, 8, 200) if args.rapide else (100, 64, 2000)
    q = min(args.q, 4) if args.rapide else args.q
    pb = cas.probleme(args.N)
    normaliser = loi_jax(cas)[1]

    # Données : trajectoires exactes du modèle complet (apprentissage, suivi), POD de main.py
    cfg0 = configuration(args, PERTES[0])
    nus_app, nus_test = materiaux(nom, cfg0.n_app, n_test, args.N)
    app = Donnees(pb, nus_app, cfg0.n_temps, normaliser)
    suivi = Donnees(pb, tirer([cas.loi] * M, n_suivi, 20_000 + cfg0.graine), cfg0.n_temps, normaliser)
    pod2 = ModelePOD(nom, d_u=2, d_nu=2, N=args.N)
    pod = pod2.rom.pod
    print(f"Apprentissage : {len(nus_app)} matériaux x {app.X.shape[1]} clichés exacts (t = s^2, plus l'équilibre) ; "
          f"suivi : {len(suivi)} matériaux à part ; test : {len(nus_test)} matériaux de main.py ; "
          f"réseau {cfg0.largeur} x {cfg0.profondeur}, Adam {cfg0.adam} + L-BFGS {cfg0.lbfgs} ; correction sur "
          f"{cfg0.modes or len(pod.ubar) - 2} modes")

    # Décodeurs : entraînés ou chargés
    print("\nDécodeurs conditionnés D(z; nu) = ubar + V z + Vb N(z, p(nu)) :")
    reseaux = decodeurs(nom, args, sortie, suffixe, pod, app, suivi)
    if args.entrainer_seulement:
        print(f"\nDécodeurs enregistrés dans {sortie} ({time.perf_counter() - debut:.0f} s)")
        raise SystemExit
    err = ErreursReference(nom, N=args.N)
    t = err.t                                                           # instants de la référence (51, de 0 à 1)
    gals = {f"variete_{perte}": GalerkinVariete(v, perte) for perte, (v, _, _) in reseaux.items()}
    pod3 = ModelePOD(nom, d_u=2, d_nu=3, N=args.N)                      # même POD, matériau entier
    v_plate = VarieteConditionnee.depuis_pod(pod, nom, app.X)
    v_plate.theta = v_plate.init(jax.random.PRNGKey(0))                 # N = 0 : POD, matériau entier
    plate = GalerkinVariete(v_plate, "plate")

    # Matériaux de test : projection, Galerkin, perte, borne a posteriori, Céa
    lignes, p_pod = evaluer_test(nom, pod, pod2, pod3, plate, gals, nus_test, t, cfg0.n_temps, n_s)
    tableau_test(lignes, p_pod, len(nus_test))

    # Liouville réduite par les caractéristiques, contre la référence
    mat = MateriauxLatents.qmc(cas, q, args.graine)
    fichiers_pinn = [RESULTATS / f"pinn_{nom}_{pb_}.pkl" for pb_ in ("transitoire", "stationnaire")]
    pinn = ModelePINN(nom, N=args.N) if all(f.exists() for f in fichiers_pinn) else None
    print(f"\nLiouville réduite : {mat.nom}, caractéristiques ; référence : {err.n} tirages"
          + ("" if pinn else " ; PINN absent (main_pinn.py) : ligne omise"))
    res, diag = propager(nom, mat, t, pod2, pod3, gals, pinn)
    noms = {k: s.nom for k, s in res.items()}
    resumes = {k: err(s)["résumé"] for k, s in res.items()}
    tableau("Erreurs contre le Monte Carlo de référence (2^20 tirages du modèle complet) :", resumes, noms,
            {k: s.duree for k, s in res.items()})
    apparie = ErreursReference.contre(res["complet"], err.h)
    appariees = {k: apparie(s)["résumé"] for k, s in res.items() if k != "complet"}
    tableau("Écarts au modèle complet aux mêmes nœuds (appariés : sans l'erreur de quadrature) :", appariees, noms)
    print("\nGalerkin sur la variété aux nœuds QMC :")
    for k, dg in diag.items():
        print(f"  {NOMS[k]:38s} : max Re lambda(d_z g(z*)) {dg['stabilite']:.1f} ; Newton |g(z*)| {dg['residu']:.0e} ; "
              f"EDO {dg['evaluations'][0]} évaluations du champ, {dg['evaluations'][1]} jacobiennes")

    # Enregistrement et figure
    choix = np.unique(np.r_[np.arange(5), np.argmax(lignes["pod"]["galerkin"]["traj"].max(axis=1))])
    k_lat = "variete_complete" if "variete_complete" in gals else next(iter(gals))
    cles = list(res)
    d = dict(t=t, q=q, graine=args.graine, n_test=len(nus_test), cles=cles, noms=noms, N=args.N, modes=args.modes,
             durees={k: res[k].duree for k in cles}, E_T={k: res[k].E_T for k in cles},
             sd_T={k: res[k].sd_T for k in cles}, Q_Teq={k: res[k].Q_Teq for k in cles},
             erreurs={k: err(res[k]) for k in cles}, appariees=appariees, diagnostics=diag,
             ref=dict(E_T=err.ref.E_T, sd_T=err.ref.sd_T, Q_Teq=err.ref.Q_Teq, sd_Teq=err.ref.sd_Teq,
                      ic_E_T=err.ic_E_T, ic_E_Teq=err.ic_E_Teq, n=err.n),
             test=lignes, perte_pod=p_pod,
             erreur_t={k: l["galerkin"]["traj"].mean(axis=0) for k, l in lignes.items()},
             bornes={k: dict(erreur_st=l["erreur_st"], borne_st=l["borne_st"]) for k, l in lignes.items()
                     if "borne_st" in l},
             historiques={perte: h for perte, (_, _, h) in reseaux.items()},
             configs={perte: vars(c) for perte, (_, c, _) in reseaux.items()},
             latents=latents(nom, pod, pod3, gals[k_lat], nus_test, t, choix), materiaux=mat.nus,
             duree=time.perf_counter() - debut)
    np.savez(f_npz, d=np.array(d, dtype=object))
    tracer(d, f_png, titre_figure(cas, d))
    print(f"\nÉcrit {f_npz} et {f_png} ({d['duree']:.0f} s)")
