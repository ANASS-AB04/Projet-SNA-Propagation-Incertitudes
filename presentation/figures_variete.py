"""Figures de la présentation et de la note détaillée sur la variété conditionnée (presentation/figures/nl_*.pdf et
*.png), au format diapositive.

Lit resultats/variete_{cas}.npz (main_variete.py, calculs PlaFRIM) ; la figure du pire matériau relance la Galerkin de
ce seul matériau avec le décodeur entraîné resultats/variete_conductivite_complete.pkl (quelques secondes).

    JAX_PLATFORMS=cpu python3 presentation/figures_variete.py
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))                                    # rend les paquets importables
from main_variete import STYLES, VERT                               # mêmes couleurs que resultats/variete_*.png
from chaleur.cas import CAS, temperature_moyenne
from reduction.modeles import ModelePOD, RESULTATS
from reduction.variete import GalerkinVariete, charger as charger_variete, trajectoires_exactes

SORTIE = Path(__file__).resolve().parent / "figures"
NOMS = {"conductivite": "Conductivité aléatoire", "source": "Source aléatoire"}
COURTS = {"complet": "complet, mêmes nœuds", "pod": "POD ($d_\\nu = 2$) + Galerkin",
          "pod_nu": "POD ($\\nu$ entier) + Galerkin", "variete_l2": "variété, perte $L^2$",
          "variete_energie": "variété, perte énergie", "variete_complete": "variété, perte complète", "pinn": "PINN"}
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "legend.fontsize": 7.5, "figure.dpi": 100})


def charger(nom):
    """Résultats de main_variete.py pour un cas (dictionnaire)."""
    return np.load(RESULTATS / f"variete_{nom}.npz", allow_pickle=True)["d"].item()


def sauver(fig, nom, legende=None, ncol=3, bas=0.12):
    """Enregistre en pdf (Beamer) et png (note) ; legende : axe dont la légende est placée sous la figure."""
    if legende is not None:
        fig.legend(*legende.get_legend_handles_labels(), loc="lower center", ncol=ncol, frameon=False)
        fig.tight_layout(rect=(0, bas, 1, 1))
    else:
        fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(SORTIE / f"{nom}.{ext}", dpi=200)
    plt.close(fig)


def grille(a):
    a.grid(alpha=0.3, which="both", lw=0.4)


def fig_apprentissage():
    """Perte complète sur les 64 matériaux de suivi, rapportée à celle de la POD (N = 0), selon l'itération."""
    fig, ax = plt.subplots(1, 2, figsize=(4.6, 2.35), sharey=True)                 # petite : lisible en colonne
    for a, nom in zip(ax, NOMS):
        d = charger(nom)
        for perte, h in d["historiques"].items():
            k = f"variete_{perte}"
            it = np.r_[0, h["iteration"]]                          # itération 0 : la POD (dernière couche nulle)
            y = np.r_[1.0, np.asarray(h["suivi_complete"]) / h["pod"]["suivi_complete"]]
            a.semilogy(it, y, label=COURTS[k], **STYLES[k])
        n_adam = d["configs"]["complete"]["adam"]
        a.axvline(n_adam, color="0.6", lw=0.6, ls=":")
        a.text(n_adam - 400, 0.4, "L-BFGS", fontsize=7, color="0.35", ha="right")
        a.text(9000, 0.4, "Adam", fontsize=7, color="0.35", ha="center")
        a.set(xlabel="itération", title=NOMS[nom].replace(" aléatoire", ""), ylim=(2e-5, 1.6), xticks=(0, 10000, 20000))
        grille(a)
    ax[0].set_ylabel("perte de suivi / POD")
    sauver(fig, "nl_apprentissage", legende=ax[0], ncol=2, bas=0.17)


def fig_erreur_t():
    """Erreur relative L2 de la Galerkin selon t, moyenne sur les 100 matériaux de test."""
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.45), sharey=True)
    for a, nom in zip(ax, NOMS):
        d = charger(nom)
        for k in ("pod", "pod_nu", "variete_l2", "variete_energie", "variete_complete"):
            a.semilogy(d["t"], d["erreur_t"][k], label=COURTS[k], **STYLES[k])
        a.set(xlabel="$t$", title=NOMS[nom])
        grille(a)
    ax[0].set_ylabel("erreur relative $L^2$ moyenne")
    sauver(fig, "nl_erreur_t", legende=ax[0], bas=0.17)


def fig_liouville():
    """|E[T(t)] - E_ref[T(t)]| : caractéristiques aux 2^8 nœuds QMC contre le Monte Carlo à 2^20 tirages."""
    fig, ax = plt.subplots(1, 2, figsize=(5.0, 1.95), sharey=True)
    noms = {"complet": "complet", "pod": "POD + Galerkin", "pinn": "PINN", "variete_complete": "variété + Galerkin"}
    for a, nom in zip(ax, NOMS):
        d = charger(nom)
        t, ref = d["t"], d["ref"]
        a.fill_between(t[1:], 1e-8, ref["ic_E_T"][1:], color="0.88", lw=0, label="IC 95 % de la réf.")
        for k in ("complet", "pod", "pinn", "variete_complete"):                  # complet au-dessus : visible
            a.semilogy(t[1:], np.abs(d["E_T"][k] - ref["E_T"])[1:], label=noms[k], zorder=4 if k == "complet" else 2,
                       **STYLES[k])
        a.set(xlabel="$t$", title=NOMS[nom], ylim=(1e-7, 4e-3), yticks=(1e-7, 1e-5, 1e-3))
        grille(a)
    ax[0].set_ylabel("$|E[T(t)] - E_{\\mathrm{réf}}[T(t)]|$")
    sauver(fig, "nl_liouville", legende=ax[0], ncol=3, bas=0.2)


def fig_borne():
    """Borne a posteriori à t = 1 contre l'erreur vraie, un point par matériau de test."""
    fig, ax = plt.subplots(1, 2, figsize=(4.7, 2.75))
    for a, nom in zip(ax, NOMS):
        d = charger(nom)
        valeurs = []
        for k in ("pod_nu", "variete_complete"):
            b = d["bornes"][k]
            a.loglog(b["erreur_st"], b["borne_st"], "o", ms=4, color=STYLES[k]["color"], alpha=0.7, mew=0,
                     label=COURTS[k])
            valeurs += [b["erreur_st"], b["borne_st"]]
        valeurs = np.concatenate(valeurs)
        lim = np.array([valeurs.min() / 1.6, valeurs.max() * 1.6])
        a.loglog(lim, lim, color="0.5", lw=0.8)
        a.text(0.96, 0.05, "borne = erreur", transform=a.transAxes, ha="right", fontsize=7, color="0.35")
        a.set(xlim=lim, ylim=lim, title=NOMS[nom].replace(" aléatoire", ""), xlabel="erreur vraie")
        a.set_aspect("equal")
        grille(a)
    ax[0].set_ylabel("borne a posteriori")
    sauver(fig, "nl_borne", legende=ax[0], ncol=1, bas=0.16)


def fig_plan_latent():
    """Plan latent : E(u(t)) exacte, Galerkin POD (nu entier) et Galerkin sur la variété, 6 matériaux de test."""
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.7))
    for a, nom in zip(ax, NOMS):
        z = charger(nom)["latents"]
        for i in range(len(z["exacte"])):
            premier = i == 0
            a.plot(*z["exacte"][i].T, color="0.15", lw=2.6, alpha=0.3, label="$E(u(t))$, solution exacte" if premier else None)
            a.plot(*z["pod_nu"][i].T, label="Galerkin POD" if premier else None, **STYLES["pod_nu"])
            a.plot(*z["variete"][i].T, color=VERT, lw=1.3, label="Galerkin sur la variété" if premier else None)
            a.plot(*z["variete_eq"][i], "+", ms=8, color=VERT, mew=1.6)
            a.plot(*z["pod_nu_eq"][i], "x", ms=6, color=STYLES["pod_nu"]["color"], mew=1.3)
        a.plot(*z["exacte"][0][0], "s", ms=6, color="0.15", mec="white", mew=1.2, zorder=3)
        a.annotate("$z_0$", z["exacte"][0][0], xytext=(4, 5), textcoords="offset points", fontsize=8)
        a.set(xlabel="$z_1$", ylabel="$z_2$", title=NOMS[nom])
        grille(a)
    sauver(fig, "nl_plan_latent", legende=ax[0], bas=0.1)


def fig_pire():
    """Le matériau de test le plus difficile (conductivité, n° 429) : dans le plan latent, puis ses profils."""
    nom = "conductivite"
    d = charger(nom)
    i = int(np.argmax(d["test"]["pod"]["galerkin"]["traj"].max(axis=1)))      # pire matériau de la POD
    nu = np.load(RESULTATS / f"monte_carlo_{nom}.npz")["nu"][400 + i][None]
    t = d["t"]
    pb = CAS[nom].probleme()
    U, Us = trajectoires_exactes(pb, nu, t)
    pod2 = ModelePOD(nom, d_u=2, d_nu=2)                               # le réduit actuel (sous-espace actif)
    Up, Ups = pod2.resoudre(nu, t)
    v, _, _ = charger_variete(RESULTATS / f"variete_{nom}_complete.pkl")
    Uv, Uvs = GalerkinVariete(v, "complete").resoudre(nu, t)
    Uproj = v.decoder(v.encoder(U), nu)
    rel = lambda V: np.linalg.norm(V[0] - U[0], axis=-1) / np.linalg.norm(U[0], axis=-1)

    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.6), gridspec_kw=dict(width_ratios=(1, 1.15)))
    a = ax[0]                                                          # plan latent : 6 matériaux de test
    z = d["latents"]                                                   # tests n° 400 à 404 et le pire (main_variete)
    choix = np.unique(np.r_[np.arange(5), i])
    z_pod = pod2.trajectoires_latentes(np.load(RESULTATS / f"monte_carlo_{nom}.npz")["nu"][400 + choix], t)
    for m in range(len(z["exacte"])):
        epais = choix[m] == i
        a.plot(*z["exacte"][m].T, color="0.15", lw=2.6, alpha=0.3)
        a.plot(*z_pod[m].T, color=STYLES["pod"]["color"], lw=1.6 if epais else 1.0)
        a.plot(*z["variete"][m].T, color=VERT, lw=1.6 if epais else 1.0)
    fin_pire = z["exacte_eq"][-1]
    a.annotate(f"n° {400 + i}", fin_pire, xytext=(-30, 12), textcoords="offset points", fontsize=7.5,
               arrowprops=dict(arrowstyle="-", color="0.4", lw=0.6))
    a.plot(*z["exacte"][0][0], "s", ms=5, color="0.15", mec="white", mew=1.0, zorder=3)
    a.annotate("$z_0$", z["exacte"][0][0], xytext=(4, 5), textcoords="offset points", fontsize=8)
    a.set(xlabel="$z_1$", ylabel="$z_2$", title="Plan latent, 6 matériaux de test")
    grille(a)

    a = ax[1]                                                          # profils du pire matériau
    j = int(np.argmin(np.abs(t - 0.1)))
    for (exact, pod, var), lab in (((U[0, j], Up[0, j], Uv[0, j]), f"$t = {t[j]:g}$"), ((Us[0], Ups[0], Uvs[0]), "équilibre")):
        legende = lab != "équilibre"
        a.plot(pb.x, exact, color="0.15", lw=2.6, alpha=0.3, label="solution exacte, $E(u(t))$" if legende else None)
        a.plot(pb.x, pod, label="Galerkin POD ($d_\\nu = 2$)" if legende else None, **STYLES["pod"])
        a.plot(pb.x, var, color=VERT, lw=1.3, label="Galerkin sur la variété (perte complète)" if legende else None)
        k = int(np.argmax(exact))
        a.annotate(lab, (pb.x[k], exact[k]), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7.5)
    for xi in (1 / 3, 2 / 3):
        a.axvline(xi, color="0.6", ls=":", lw=0.8)
    a.set(xlabel="$x$", ylabel="$u$", ylim=(0, 0.34),
          title=f"n° {400 + i} : $k = ({', '.join(f'{c:.2f}' for c in nu[0])})$")
    grille(a)
    fig.legend(*ax[1].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(SORTIE / f"nl_pire.{ext}", dpi=200)
    plt.close(fig)
    print(f"  n° {400 + i} : erreur max POD {rel(Up).max():.3f}, variété {rel(Uv).max():.4f}, "
          f"projection {rel(Uproj).max():.4f} ; à t = 0 : POD {rel(Up)[0]:.1e}, variété {rel(Uv)[0]:.1e} ; "
          f"T* exact {temperature_moyenne(Us)[0]:.5f}, POD {temperature_moyenne(Ups)[0]:.5f}, "
          f"variété {temperature_moyenne(Uvs)[0]:.5f}")


if __name__ == "__main__":
    SORTIE.mkdir(exist_ok=True)
    for f in (fig_apprentissage, fig_erreur_t, fig_liouville, fig_borne, fig_plan_latent, fig_pire):
        f()
        print(f"{f.__name__} : OK")
