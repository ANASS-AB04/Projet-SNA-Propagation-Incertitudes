"""Liouville réduite (support d'Iollo, p. 2-3) avec la POD ou avec le PINN : erreurs contre le Monte Carlo de référence.

    python main_liouville_pinn.py --cas conductivite                   # POD et PINN, Q = 2^8 nœuds QMC, grille 200 x 80
    python main_liouville_pinn.py --cas source --modele pinn --q 10    # PINN seul, 2^10 nœuds
    python main_liouville_pinn.py --cas conductivite --convergence      # + volumes finis 50 x 20, 100 x 40, 200 x 80
    python main_liouville_pinn.py --cas source --figure                 # figure seule, depuis le .npz

Prérequis : main.py (POD), main_pinn.py (PINN), main_reference.py (référence à 2^20 tirages). Les classes sont dans
reduction/liouville.py (vérifiées par validation/valid_liouville.py) ; ce script ne fait que les assembler.
Toutes les variantes utilisent les mêmes nœuds QMC nu_q (Sobol brouillé, poids 1/Q), ce qui sépare les erreurs :

    complet, caractéristiques                     quadrature QMC seule (plancher)
    complet, matériau réduit nu~ = D(E(nu))       + réduction du matériau (d_nu = 2)
    POD, caractéristiques                         + POD (d_u = 2) et Galerkin
    POD, volumes finis                            + volumes finis (algorithme de main_liouville.py)
    PINN, caractéristiques                        erreur du PINN seule (nu entier, pas de plan latent)
    PINN -> POD + dynamique apprise, caract.      + projection sur 2 modes et dynamique apprise (fermeture)
    PINN -> POD + dynamique apprise, VF           + volumes finis

Erreurs contre resultats/reference_{cas}.npz : E[T(t)] et sigma[T(t)] (Linf, L2), E[u] et sigma[u] en (x, t), lois
de T(t) (W1/sigma, W2/sigma, KS, max sur t > 0) et de T* ; puis les mêmes écarts au complet aux mêmes nœuds
(appariés : sans l'erreur de quadrature commune). Écrit resultats/liouville_pinn_{cas}.npz et .png.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from chaleur.solveurs_jax import appareil                              # float64 de JAX : en premier
from chaleur.cas import CAS
from reduction.modeles import charger_modele
from reduction.liouville import (MateriauxLatents, GalerkinPOD, InferenceOperateurs, Caracteristiques, VolumesFinis,
                                 ErreursReference)

dossier = Path(__file__).resolve().parent / "resultats"
GRILLES = [(50, 20), (100, 40), (200, 80)]
# Couleur : le modèle (gris : complet, bleu : POD, orange : PINN) ; trait : le transport et la variante.
STYLES = {"complet": dict(color="0.15", ls="-", lw=1.0),
          "complet_reduit": dict(color="0.55", ls=":", lw=1.3),
          "pod": dict(color="C0", ls="-", lw=1.5),
          "pod_vf": dict(color="C0", ls="--", lw=1.5),
          "pinn": dict(color="C1", ls="-", lw=1.5),
          "pinn_latent": dict(color="C1", ls="-.", lw=1.5),
          "pinn_vf": dict(color="C1", ls="--", lw=1.5)}
COLONNES = [("E[T(t)] Linf", "E[T] Linf"), ("sigma[T(t)] Linf rel.", "σ[T] rel"), ("E[u] L2 rel.", "E[u] L2r"),
            ("sigma[u] L2 rel.", "σ[u] L2r"), ("max_t W1/sigma", "W1/σ"), ("max_t W2/sigma", "W2/σ"),
            ("max_t KS", "KS"), ("|E[T*]|", "|ΔE[T*]|"), ("sigma[T*] rel.", "σ[T*] rel"), ("W1/sigma T*", "W1/σ T*"),
            ("KS T*", "KS T*")]


def propager(nom, methodes, mat, t, vf):
    """Les variantes (clé -> Statistiques), les dynamiques latentes et leurs diagnostics de fermeture."""
    car, nom_vf = Caracteristiques(), f"VF {vf.n1} x {vf.n2}"
    complet = charger_modele("complet", nom)
    res, dyns, diag = {"complet": car.propager(complet, mat, t, "complet, caractéristiques")}, {}, {}
    if "pod" in methodes:
        gal = GalerkinPOD(charger_modele("pod", nom))
        reduits = MateriauxLatents(gal.parametres(mat.nus), mat.poids)
        res["complet_reduit"] = car.propager(complet, reduits, t, "complet, matériau réduit ν̃")
        res["pod"] = car.propager(gal, mat, t, "POD, caractéristiques")
        res["pod_vf"] = vf.propager(gal, mat, t, f"POD, {nom_vf}")
        dyns["pod"] = gal
        diag["pod"] = dict(source="complet", fermeture=gal.fermeture(complet, mat.nus, t),
                           stabilite=float(gal.stabilite(mat.nus).max()))
    if "pinn" in methodes:
        pinn = charger_modele("pinn", nom)
        debut = time.perf_counter()
        inf = InferenceOperateurs(pinn)
        duree = time.perf_counter() - debut
        res["pinn"] = car.propager(pinn, mat, t, "PINN, caractéristiques")
        res["pinn_latent"] = car.propager(inf, mat, t, "PINN → POD + dyn. apprise, caract.")
        res["pinn_vf"] = vf.propager(inf, mat, t, f"PINN → POD + dyn. apprise, {nom_vf}")
        dyns["pinn"] = inf
        diag["pinn"] = dict(source="PINN", fermeture=inf.fermeture(pinn, mat.nus, t),
                            stabilite=float(inf.stabilite(mat.nus).max()), residu_apprentissage=inf.residu_apprentissage,
                            residu_validation=inf.residu(mat.nus), duree=duree)
    return res, dyns, diag


def tableau(titre, resumes, noms, durees=None):
    print(f"\n{titre}")
    print(f"  {'':44s}" + "".join(f"{c:>10s}" for _, c in COLONNES) + ("  durée" if durees else ""))
    for k, r in resumes.items():
        print(f"  {noms[k]:44s}" + "".join(f"{r[c]:10.1e}" for c, _ in COLONNES)
              + (f"  {durees[k]:5.0f} s" if durees else ""))


def convergence(dyns, mat, t, err, moteur, deja):
    """Volumes finis sur 3 grilles contre les caractéristiques de la même dynamique (ordre attendu : 1)."""
    res = {}
    print("\nConvergence des volumes finis vers les caractéristiques de la même dynamique (max_t |dE[T(t)]|) :")
    for cle, dyn in dyns.items():
        E_car = Caracteristiques().propager(dyn, mat, t).E_T
        lignes = []
        for n1, n2 in GRILLES:
            s = deja[cle] if (n1, n2) == deja["grille"] else VolumesFinis(n1, n2, moteur=moteur).propager(dyn, mat, t)
            r = err(s)["résumé"]
            lignes.append(dict(grille=(n1, n2), dz=s.extra["nuages"].dz[0], ecart=float(np.abs(s.E_T - E_car).max()),
                               E_Linf=r["E[T(t)] Linf"], W1=r["max_t W1/sigma"], duree=s.duree))
        ordre = np.log(lignes[-2]["ecart"] / lignes[-1]["ecart"]) / np.log(lignes[-2]["dz"] / lignes[-1]["dz"])
        print(f"  {str(dyn):42s} : " + " / ".join(f"{l['ecart']:.1e} ({l['grille'][0]} x {l['grille'][1]})"
                                                 for l in lignes) + f" ; ordre {ordre:.2f}")
        res[cle] = dict(lignes=lignes, ordre=float(ordre))
    return res


def nuage(a, n, couleur, titre):
    """Densité latente des volumes finis à t = 1 (gris) et caractéristiques exactes (traits ; points : z(1; nu_q)),
    avec un zoom sur le nuage, où se voit la diffusion numérique."""
    (b1, b2), (dz1, dz2) = n["bords"], n["dz"]
    densite = np.ma.masked_less_equal(n["masses"] / (dz1 * dz2), 0).T
    fin = n["chemins"][:, -1]
    a.pcolormesh(b1, b2, densite, cmap="Greys", shading="flat")
    for chemin in n["chemins"][::max(1, len(n["chemins"]) // 32)]:
        a.plot(chemin[:, 0], chemin[:, 1], color=couleur, lw=0.5, alpha=0.7)
    a.set(xlabel="$z_1$", ylabel="$z_2$", title=titre)
    i, j = np.nonzero(n["masses"] > 1e-3 * n["masses"].max())
    bas = np.minimum([b1[i.min()], b2[j.min()]], fin.min(axis=0))
    haut = np.maximum([b1[i.max() + 1], b2[j.max() + 1]], fin.max(axis=0))
    marge = 0.1 * (haut - bas)
    zoom = a.inset_axes([0.6, 0.6, 0.38, 0.37])
    zoom.pcolormesh(b1, b2, densite, cmap="Greys", shading="flat")
    zoom.scatter(fin[:, 0], fin[:, 1], s=3, color=couleur, lw=0)
    zoom.set(xlim=(bas[0] - marge[0], haut[0] + marge[0]), ylim=(bas[1] - marge[1], haut[1] + marge[1]))
    zoom.tick_params(labelsize=7)
    a.indicate_inset_zoom(zoom, edgecolor="0.4")


def tracer(d, fichier, titre):
    """Figure 2 x 3 : erreurs contre la référence selon t, quantiles de T*, nuages latents à t = 1."""
    t, ref, cles, noms = d["t"], d["ref"], d["cles"], d["noms"]
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
    p = (np.arange(len(ref["Q_Teq"])) + 0.5) / len(ref["Q_Teq"])
    L, Q = len(p), 2 ** d["q"]
    atomes = np.arange(L // Q // 2, L, L // Q)                    # milieu de chaque palier : k-ième statistique d'ordre
    atomes = atomes[(p[atomes] >= 0.01) & (p[atomes] <= 0.99)]
    for k in cles:
        st = STYLES[k]
        ax[0, 0].semilogy(t[1:], np.abs(d["E_T"][k] - ref["E_T"])[1:], label=noms[k], **st)
        ax[0, 1].semilogy(t[1:], d["W1"][k], **st)
        ax[1, 2].semilogy(t[1:], (np.abs(d["sd_T"][k] - ref["sd_T"]) / ref["sd_T"])[1:], **st)
        if k != "complet" and not k.endswith("_vf"):                # T* des VF = T* des caractéristiques : z*(nu)
            ax[0, 2].plot(p[atomes], ((d["Q_Teq"][k] - d["Q_Teq"]["complet"]) / ref["sd_Teq"])[atomes], **st)
    ax[0, 0].semilogy(t[1:], ref["ic_E_T"][1:], color="0.82", lw=5, zorder=0, solid_capstyle="butt",
                      label="IC 95 % de la référence ($2^{20}$ tirages)")
    ax[0, 0].set(xlabel="$t$", ylabel="$|E[T(t)] - E_{réf}[T(t)]|$", title="Moyenne de $T(t)$ : écart à la référence")
    ax[0, 1].set(xlabel="$t$", ylabel="$W_1 / \\sigma_{réf}$", title="Loi de $T(t)$ : distance de Wasserstein $W_1/\\sigma$")
    ax[1, 2].set(xlabel="$t$", ylabel="$|\\sigma - \\sigma_{réf}| / \\sigma_{réf}$", title="Écart-type de $T(t)$ : écart relatif")
    ax[0, 2].axhline(0, color="0.6", lw=0.6)
    quadrature, = ax[0, 2].plot(p[atomes], ((d["Q_Teq"]["complet"] - ref["Q_Teq"]) / ref["sd_Teq"])[atomes],
                                color="0.75", lw=0.8, zorder=0)
    ax[0, 2].legend([quadrature], ["complet − référence : quadrature QMC"], loc="lower left", fontsize=8)
    ax[0, 2].text(0.98, 0.97, "VF : même $T^*$ que les caractéristiques", transform=ax[0, 2].transAxes, ha="right",
                  va="top", fontsize=8, color="0.3")
    ax[0, 2].set(xlabel="niveau $p$", ylabel="$(F^{-1}(p) - F^{-1}_{complet}(p)) / \\sigma_{réf}$",
                 title="Loi de $T^*$ : écart des quantiles au complet\n"
                       "aux mêmes nœuds ($1\\,\\% \\leq p \\leq 99\\,\\%$)")
    for j, k in enumerate(["pod_vf", "pinn_vf"]):
        if k not in d["nuages"]:
            ax[1, j].set_axis_off()
            continue
        nuage(ax[1, j], d["nuages"][k], STYLES[k]["color"],
              f"{noms[k]}\ndensité à $t = {t[-1]:g}$ (gris) ; caractéristiques exactes (traits, points)")
    for a in (ax[0, 0], ax[0, 1], ax[0, 2], ax[1, 2]):
        a.grid(alpha=0.3, which="both", lw=0.4)
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle(titre)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(fichier, dpi=150)


def enregistrer(nom, args, mat, res, err, appariees, diag, conv):
    cles = list(res)
    d = dict(t=err.t, q=args.q, graine=args.graine, grille=args.grille, cles=cles,
             noms={k: res[k].nom for k in cles}, durees={k: res[k].duree for k in cles},
             E_T={k: res[k].E_T for k in cles}, sd_T={k: res[k].sd_T for k in cles},
             Q_Teq={k: res[k].Q_Teq for k in cles},
             W1={k: err(res[k])["W1/sigma T(t)"] for k in cles},
             erreurs={k: err(res[k]) for k in cles}, appariees=appariees, diagnostics=diag, convergence=conv,
             ref=dict(E_T=err.ref.E_T, sd_T=err.ref.sd_T, Q_Teq=err.ref.Q_Teq, sd_Teq=err.ref.sd_Teq,
                      ic_E_T=err.ic_E_T, ic_E_Teq=err.ic_E_Teq, n=err.n),
             nuages={k: dict(masses=n.masses[-1], bords=n.bords, dz=n.dz, chemins=n.chemins, dt=n.dt, pas=n.pas)
                     for k in cles if (n := res[k].extra.get("nuages")) is not None},
             materiaux=mat.nus)
    np.savez(dossier / f"liouville_pinn_{nom}.npz", d=np.array(d, dtype=object))
    return d


def redessiner(nom, cas):
    d = np.load(dossier / f"liouville_pinn_{nom}.npz", allow_pickle=True)["d"].item()
    tracer(d, dossier / f"liouville_pinn_{nom}.png", titre_figure(cas, d))
    print(f"{dossier / f'liouville_pinn_{nom}.png'} redessinée")


def titre_figure(cas, d):
    return (f"{cas.titre} — Liouville réduite, $Q = 2^{{{d['q']}}}$ nœuds QMC, volumes finis "
            f"{d['grille'][0]} x {d['grille'][1]} ; erreurs contre le Monte Carlo à $2^{{20}}$ tirages")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Liouville réduite (POD ou PINN) : erreurs contre la référence.")
    p.add_argument("--cas", choices=list(CAS), required=True)
    p.add_argument("--modele", choices=["pod", "pinn", "les_deux"], default="les_deux")
    p.add_argument("--q", type=int, default=8, help="log2 du nombre de nœuds QMC (défaut 8 : 256 matériaux)")
    p.add_argument("--graine", type=int, default=0, help="graine du brouillage de Sobol")
    p.add_argument("--grille", type=int, nargs=2, default=(200, 80), metavar=("N1", "N2"), help="volumes finis")
    p.add_argument("--moteur", choices=["jax", "numpy"], default="jax", help="boucle des volumes finis")
    p.add_argument("--convergence", action="store_true", help="volumes finis sur les grilles 50x20, 100x40, 200x80")
    p.add_argument("--figure", action="store_true", help="refait seulement la figure depuis le .npz existant")
    args = p.parse_args()
    nom, cas = args.cas, CAS[args.cas]
    if args.figure:
        redessiner(nom, cas)
        raise SystemExit
    args.grille = tuple(args.grille)
    print(f"{cas.titre} — {appareil()}")
    err = ErreursReference(nom)
    t = err.t
    mat = MateriauxLatents.qmc(cas, args.q, args.graine)
    vf = VolumesFinis(*args.grille, moteur=args.moteur)
    methodes = ["pod", "pinn"] if args.modele == "les_deux" else [args.modele]
    print(f"Matériaux : {mat.nom} ; transport : caractéristiques et {vf} (moteur {args.moteur}) ; "
          f"référence : {err.n} tirages (IC 95 % : E[T*] ± {err.ic_E_Teq:.0e}, E[T(t)] ± {err.ic_E_T.max():.0e})")

    res, dyns, diag = propager(nom, methodes, mat, t, vf)
    noms = {k: s.nom for k, s in res.items()}
    resumes = {k: err(s)["résumé"] for k, s in res.items()}
    tableau("Erreurs contre le Monte Carlo de référence (2^20 tirages du modèle complet) :", resumes, noms,
            {k: s.duree for k, s in res.items()})
    apparie = ErreursReference.contre(res["complet"], err.h)
    appariees = {k: apparie(s)["résumé"] for k, s in res.items() if k != "complet"}
    tableau("Écarts au modèle complet aux mêmes nœuds (appariés : sans l'erreur de quadrature) :", appariees, noms)

    print("\nFermeture (support, p. 2) sur les mêmes matériaux, moyenne / max : la projection D(E(u)) est la meilleure "
          "approximation dans le plan latent")
    for k, dg in diag.items():
        f = dg["fermeture"]
        ligne = (f"  {str(dyns[k]):42s} (source : {dg['source']}) : max_t |dT| projection "
                 f"{f['projection : max_t |dT|'][0]:.1e} / {f['projection : max_t |dT|'][1]:.1e}, dynamique "
                 f"{f['dynamique : max_t |dT|'][0]:.1e} / {f['dynamique : max_t |dT|'][1]:.1e} ; |dT*| projection "
                 f"{f['projection : |dT*|'][0]:.1e}, dynamique {f['dynamique : |dT*|'][0]:.1e} ; "
                 f"max Re lambda {dg['stabilite']:.1f}")
        if "residu_validation" in dg:
            ligne += (f"\n  {'':42s} résidu sur dz/dt : apprentissage {dg['residu_apprentissage']:.1e} "
                      f"(400 matériaux), validation {dg['residu_validation']:.1e} ({len(mat)} nœuds QMC, jamais vus) ; "
                      f"apprentissage en {dg['duree']:.0f} s")
        print(ligne)
    for k in ("pod_vf", "pinn_vf"):
        if k in res:
            n = res[k].extra["nuages"]
            print(f"  {noms[k]} : {n.pas} pas (dt = {n.dt:.1e}), masse de chaque nuage à 1 ± "
                  f"{np.abs(n.masse_nuages - 1).max():.0e}, densité min {n.min_P:.0e}")

    conv = None
    if args.convergence:
        conv = convergence(dyns, mat, t, err, args.moteur,
                           {"grille": args.grille, **{k: res[f"{k}_vf"] for k in dyns}})
    d = enregistrer(nom, args, mat, res, err, appariees, diag, conv)
    tracer(d, dossier / f"liouville_pinn_{nom}.png", titre_figure(cas, d))
    print(f"\nÉcrit {dossier / f'liouville_pinn_{nom}.npz'} et {dossier / f'liouville_pinn_{nom}.png'}")
