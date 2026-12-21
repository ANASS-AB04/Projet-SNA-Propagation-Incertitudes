"""Figures de la présentation sur la Liouville en volumes finis sur la variété (presentation/figures/lv_*.pdf et
*.png), au format diapositive.

Lit resultats/modes_{cas}.npz (main_modes.py), resultats/liouville_variete_{cas}.npz (main_liouville_variete.py) et
resultats/vitesses_{cas}.npz (main_vitesses.py) ; aucun calcul.

    python3 presentation/figures_liouville_variete.py
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

RACINE = Path(__file__).resolve().parents[1]
RESULTATS = RACINE / "resultats"
SORTIE = Path(__file__).resolve().parent / "figures"
NOMS = {"conductivite": "Conductivité aléatoire", "source": "Source aléatoire"}
BLEU, ORANGE, VERT = "#257de0", "#f47230", "#00b894"          # créneaux 1 à 3, dans cet ordre (palette validée)
NOIR, GRIS = "#191919", "#666666"
MAILLAGES = {50: BLEU, 74: ORANGE, 101: VERT}                   # N + 1 = 51, 75, 102
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "legend.fontsize": 7.5, "figure.dpi": 100,
                     "lines.linewidth": 1.5})


def charger(fichier):
    return np.load(RESULTATS / fichier, allow_pickle=True)["d"].item()


def sauver(fig, nom, legende=None, ncol=3, bas=0.14):
    """Enregistre en pdf (Beamer) et png ; legende : axe dont la légende est placée sous la figure."""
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


def fig_modes():
    """Valeurs singulières des clichés exacts (norme L2) aux trois maillages, et le bruit de discrétisation de chacun."""
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.6), sharey=True)
    for a, nom in zip(ax, NOMS):
        d = charger(f"modes_{nom}.npz")
        s = np.asarray(d["resultats"][101]["L2"]["s_N"])[:30]                 # identiques aux trois maillages
        a.semilogy(np.arange(1, len(s) + 1), s, "o-", color=NOIR, ms=2.5, lw=1,
                   label="$\\sigma_i$ (les mêmes aux trois maillages)")
        for n, c in MAILLAGES.items():
            r = {k: charger(f"modes_{k}.npz")["resultats"][n]["r"] for k in NOMS}
            a.axhline(d["resultats"][n]["L2"]["bruits"]["disc"][1], color=c, ls="--", lw=1.2,
                      label=f"$\\|E_\\mathrm{{disc}}\\|_2$, $N + 1 = {n + 1}$ "
                            f"($r = {r['conductivite']}$ ; ${r['source']}$)")
        a.axhline(d["resultats"][50]["L2"]["bruits"]["BDF"][1], color=GRIS, ls=":", lw=1.2,
                  label="$\\|E_\\mathrm{BDF}\\|_2$ (tolérance du BDF)")
        a.set(title=NOMS[nom], xlabel="indice $i$ du mode", ylim=(1e-8, 50))
        grille(a)
    ax[0].set_ylabel("valeur singulière ($L^2$)")
    sauver(fig, "lv_modes", legende=ax[0], ncol=3, bas=0.24)


def fig_liouville_t():
    """|E[T(t)] - E_ref[T(t)]| : caractéristiques (complet, POD, variété à r modes) et volumes finis de la variété."""
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.6), sharey=True)
    for a, nom in zip(ax, NOMS):
        d = charger(f"liouville_variete_{nom}.npz")
        t, L = d["t"], d["lignes"]
        a.fill_between(t[1:], 1e-9, d["ic_E_T"][1:], color="0.88", label="IC à 95 % de la référence")
        for cle, c, st, lab in (("complet|car", NOIR, "-", "complet, caractéristiques"),
                                ("pod_nu|car", BLEU, "-", "POD, caractéristiques"),
                                ("pod_nu|nuage", BLEU, "--", "POD, volumes finis $200 \\times 80$"),
                                ("variete_r|car", VERT, "-", f"variété ($r = {d['r']}$), caractéristiques"),
                                ("variete_r|nuage", VERT, "--", "variété, volumes finis $200 \\times 80$")):
            a.semilogy(t[1:], np.maximum(L[cle]["dE_t"][1:], 1e-9), st, color=c, label=lab)
        a.set(title=NOMS[nom], xlabel="$t$", ylim=(1e-7, 1e-2))
        grille(a)
    ax[0].set_ylabel("$|E[T(t)] - E_\\mathrm{ref}[T(t)]|$")
    sauver(fig, "lv_liouville_t", legende=ax[0], ncol=3, bas=0.22)


def fig_convergence():
    """Volumes finis contre caractéristiques (variété à r modes, boîte par nuage) : moments et Wasserstein latent."""
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.5))
    for nom, c in (("conductivite", BLEU), ("source", ORANGE)):
        d = charger(f"liouville_variete_{nom}.npz")
        r = d["convergence"][("variete_r", "nuage")]
        n1 = np.array([p["n1"] for p in r["points"]])
        for a, cle, o in ((ax[0], "dE", "dE"), (ax[1], "W1_lat", "W1_lat")):
            y = np.array([p[cle] for p in r["points"]])
            a.loglog(n1, y, "o-", color=c, ms=4, label=f"{NOMS[nom].split()[0].lower()} (ordre {r['ordres'][o]:.2f})")
    for a, pente, y0 in ((ax[0], 1, 1.6e-2), (ax[1], 0.5, 0.45)):
        n = np.array([50, 400])
        a.loglog(n, y0 * (n / 50.0)**-pente, ":", color=GRIS, lw=1.2, label=f"pente {pente:g}")
        a.set(xlabel="mailles $n_1$ ($n_2 = 0{,}4\\,n_1$)", xticks=[50, 100, 200, 400], xticklabels=["50", "100", "200", "400"])
        a.minorticks_off()
        a.legend(frameon=False)
        grille(a)
    ax[0].set(title="max$_t\\,|\\Delta E[T]|$", ylabel="volumes finis − caractéristiques")
    ax[1].set(title="max$_t\\,\\Sigma_q\\, w_q W_1(p_q, \\delta_{z_q})$ (plan latent)")
    sauver(fig, "lv_convergence")


def fig_couts():
    """En ligne : coût par matériau selon N ; total : hors ligne + n x en ligne, à N = 50 (conductivité)."""
    d = charger("vitesses_conductivite.npz")
    res, ns = d["resultats"], d["maillages"]
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.6))
    series = (("complet exact", NOIR, "-", "complet exact"), ("complet BDF", GRIS, "--", "complet, BDF creux"),
              ("variété", ORANGE, "-", "variété + Galerkin"), ("volumes finis", BLEU, "-", "volumes finis (un nuage)"))
    for k, c, st, lab in series:
        y = [res[n]["en_ligne"][k] for n in ns]
        ax[0].loglog(ns, y, st, color=c, marker="o", ms=3, label=lab)
    ax[0].set(xlabel="$N$", ylabel="secondes par matériau", title="En ligne : un matériau (conductivité)")
    grille(ax[0])
    n = np.logspace(0, 6.5, 200)
    c, H = res[50]["en_ligne"], sum(res[50]["hors_ligne"].values())
    ax[1].loglog(n, n * c["complet exact"], "-", color=NOIR, label="complet exact")
    ax[1].loglog(n, H + n * c["variété"], "-", color=ORANGE, label="variété (hors ligne + en ligne)")
    for x, lab in ((d["Q"], "grille\n$10^3$"), (d["n_mc"], "MC\n$2^{20}$")):
        ax[1].axvline(x, color=GRIS, ls=":", lw=1)
        ax[1].text(x * 1.15, 2e-3, lab, fontsize=7, color=GRIS, va="bottom")
    ax[1].set(xlabel="nombre de matériaux évalués", ylabel="secondes", title="Total à $N = 50$")
    ax[1].set_ylim(top=1e8)                                         # légende au-dessus des courbes
    ax[1].legend(frameon=False, fontsize=7, loc="upper left")
    grille(ax[1])
    sauver(fig, "lv_couts", legende=ax[0], ncol=4, bas=0.12)


if __name__ == "__main__":
    SORTIE.mkdir(exist_ok=True)
    for f in (fig_modes, fig_liouville_t, fig_convergence, fig_couts):
        f()
        print(f"  {f.__name__} : écrite")
