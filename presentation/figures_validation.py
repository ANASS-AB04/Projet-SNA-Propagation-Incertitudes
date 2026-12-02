"""Figures de la présentation et de la note de vérification (presentation/figures/v_*.pdf et *.png), format diapositive.

Lit les résultats des scripts de vérification (resultats/verif_*.npz) et réutilise leurs fonctions de tracé, avec des
légendes courtes adaptées à la taille d'une diapositive ; construit aussi le bilan d'erreur sur E[T*].

    python3 validation/verif_solveur.py && python3 validation/verif_monte_carlo.py && python3 validation/verif_reduction.py
    python3 presentation/figures_validation.py
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))                                    # rend les paquets importables
from validation import verif_solveur as vs, verif_monte_carlo as vm, verif_reduction as vr

RESULTATS = RACINE / "resultats"
SORTIE = Path(__file__).resolve().parent / "figures"
CAS = ("conductivite", "source")
COURT = {"conductivite": "Conductivité", "source": "Source"}
L = 5.5                                                            # largeur utile d'une diapositive 16:9 (pouces) : échelle 1
LEG = 6.2                                                          # taille des légendes
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 6.5,
                     "ytick.labelsize": 6.5, "legend.fontsize": LEG, "lines.markersize": 3.5, "figure.dpi": 100,
                     "axes.titlepad": 3})


def extraire(npz, prefixe):
    """Clés « prefixe_cle » d'un npz aplati -> dictionnaire {cle: tableau}."""
    return {k[len(prefixe) + 1:]: npz[k] for k in npz.files if k.startswith(prefixe + "_")}


def sans_legende(*axes):
    for a in axes:
        if a.get_legend() is not None:
            a.get_legend().remove()


def renommer(ax, labels, **kw):
    """Légende de ax avec des libellés courts, dans l'ordre des courbes tracées."""
    h, _ = ax.get_legend_handles_labels()
    ax.legend(h, labels, fontsize=LEG, framealpha=0.92, **kw)


def legende_bas(fig, handles, labels, x=0.5, ncol=3):
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(x, 0), ncol=ncol, frameon=False, fontsize=LEG,
               handlelength=1.8, columnspacing=1.2)


def legende_cas(fig, x=0.5):
    legende_bas(fig, [Line2D([], [], color=vs.COULEURS[n], lw=1.6) for n in CAS], [vm.NOMS[n] for n in CAS], x, ncol=2)


def sauver(fig, nom, bas=0.0):
    fig.tight_layout(rect=(0, bas, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(SORTIE / f"{nom}.{ext}", dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------------
def fig_espace(s):
    """Légende des schémas dans chaque panneau (coin vide en haut à gauche) ; étoile et pentes en bas, communes."""
    fig, ax = plt.subplots(1, 2, figsize=(L, 1.85), sharey=True)
    for a, nom in zip(ax, CAS):
        d = extraire(s, f"espace_{nom}")
        vs.tracer_espace(a, d, nom)
        a.set(title=f"{COURT[nom]} : erreur sur $T^*$ selon $h$", ylim=(5e-8, 5e-2))
        o = {k: float(d[f"ordre_{k}"]) for k in ("trap_al", "trap_nal", "noeuds_al", "moy_al", "moy_nal") if f"ordre_{k}" in d}
        if nom == "conductivite":
            lab = [f"interfaces sur nœuds : {o['trap_al']:.2f}", f"entre deux nœuds : {o['trap_nal']:.2f}",
                   f"moyenne des nœuds : {o['noeuds_al']:.2f}"]
        else:
            lab = [f"aux nœuds (production) : {o['trap_al']:.2f}", f"aux nœuds, entre deux : {o['trap_nal']:.2f}",
                   f"moyennée sur la maille : {o['moy_al']:.2f}", f"moyennée, entre deux : {o['moy_nal']:.2f}"]
        h, _ = a.get_legend_handles_labels()
        a.legend(h[:len(lab)], lab, loc="lower right" if nom == "conductivite" else "upper left", fontsize=5.6, framealpha=0.92, handlelength=1.5, borderpad=0.3, labelspacing=0.25)
    ax[1].set_ylabel("")
    legende_bas(fig, [Line2D([], [], marker="*", color="0.6", mec="k", ms=10, ls="none"),
                      Line2D([], [], color="k", ls=":", lw=0.8), Line2D([], [], color="k", ls="--", lw=0.8)],
                ["$N = 50$ (production)", "pente 1", "pente 2"], ncol=3)
    sauver(fig, "v_espace", bas=0.08)


def fig_temps(s):
    fig, ax = plt.subplots(1, 2, figsize=(L, 1.7))
    dt = {nom: extraire(s, f"temps_{nom}") for nom in CAS}
    de = {nom: extraire(s, f"equil_{nom}") for nom in CAS}
    vs.tracer_temps(ax[0], dt)
    vs.tracer_equilibre(ax[1], de)
    ax[0].set_title("Temps : erreur du BDF selon rtol")
    ax[1].set_title("$\\|u(t) - u^*\\|_h$, pointillés : $e^{\\lambda_1 t}$")
    renommer(ax[0], [f"{COURT[n]} (pente {float(dt[n]['pente']):.2f})" for n in CAS], loc="upper right")
    lam = [float(de["conductivite"]["lam1_0"]), float(de["conductivite"]["lam1_1"]), float(de["source"]["lam1_0"])]
    renommer(ax[1], [f"conductivité lente, $\\lambda_1 = {lam[0]:.2f}$", f"conductivité rapide, $\\lambda_1 = {lam[1]:.2f}$",
                     f"source, $\\lambda_1 = {lam[2]:.2f}$"], loc="lower left")
    sauver(fig, "v_temps")


def fig_convergence_mc(m):
    conv = {nom: extraire(m, f"conv_{nom}") for nom in CAS}
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.75))
    vm.tracer_rmse(ax[0], conv)
    vm.tracer_couverture(ax[1], conv)
    vm.tracer_ks(ax[2], conv)
    ax[0].set(title="RMSE de l'estimateur", ylabel="RMSE ($R = 200$)")
    ax[1].set(title="Couverture de l'IC à 95 %", ylabel="fraction des IC")
    ax[2].set(title="Loi : distance KS", ylabel="$E \\sup |F_n - F|$")
    k = dict(color="k", ls="none", ms=4)
    ax[1].legend([Patch(color="0.9")], [f"0,95 ± binomial ($R = 200$)"], loc="lower right", fontsize=LEG)
    ax[2].legend([Line2D([], [], color="k", lw=0.9), Line2D([], [], color="k", ls="--", lw=0.9)],
                 ["$0{,}87 / \\sqrt{n}$", "borne DKW 95 %"], loc="upper right", fontsize=LEG)
    legende_bas(fig, [Line2D([], [], color=vs.COULEURS[n], lw=1.6) for n in CAS] +
                [Line2D([], [], marker="o", **k), Line2D([], [], marker="s", mfc="none", **k), Line2D([], [], color="k", lw=0.9)],
                [vm.NOMS[n] for n in CAS] + ["RMSE de la moyenne", "RMSE de l'écart-type", "$\\sigma / \\sqrt{n}$"], ncol=5)
    sauver(fig, "v_convergence_mc", bas=0.09)


def fig_production(m):
    fig, ax = plt.subplots(1, 3, figsize=(L, 1.75), gridspec_kw={"width_ratios": (1, 1, 0.9)})
    for a, nom in zip(ax, CAS):
        vm.tracer_moyenne_cumulee(a, extraire(m, f"prod_{nom}"), extraire(m, f"ref_{nom}"), nom)
        a.set(title=f"{COURT[nom]} : $\\bar T^*_n$, $z = {float(m[f'prod_{nom}_z_eq']):+.2f}$", xlabel="$n$")
    ax[1].set_ylabel("")
    vm.tracer_z(ax[2], {nom: extraire(m, f"prod_{nom}") for nom in CAS})
    ax[2].set(title="$z(t)$ à $n = 500$", ylabel="$z(t)$")
    sans_legende(*ax)
    legende_bas(fig, [Patch(color="0.88"), Line2D([], [], color="k", lw=1)] +
                [Line2D([], [], color=vs.COULEURS[n], lw=1.4) for n in CAS],
                ["zone à 95 % autour de la référence", "référence"] + [vm.NOMS[n] for n in CAS], ncol=4)
    sauver(fig, "v_production", bas=0.09)


def fig_references(m):
    fig, ax = plt.subplots(1, 2, figsize=(L, 1.65))
    vm.tracer_gauss_hermite(ax[0], extraire(m, "ref_conductivite"))
    vm.tracer_ecart_type(ax[1], {nom: extraire(m, f"prod_{nom}") for nom in CAS})
    ax[0].set(title="Conductivité : quadrature de Gauss-Hermite", xlabel="nœuds par direction $q$ ($q^3$ résolutions)", ylabel="écart à $q = 12$")
    ax[1].set_title("Écart-type : production / référence")
    renommer(ax[0], ["$E[T^*]$", "écart-type de $T^*$"], loc="upper right")
    renommer(ax[1], ["conductivité", "source", "zone à 95 % (loi normale)"], loc="lower right")
    sauver(fig, "v_references")


def fig_reduit_uq(r):
    fig, ax = plt.subplots(1, 2, figsize=(L, 1.8))
    for a, nom in zip(ax, CAS):
        vr.tracer_uq(a, extraire(r, f"uq_{nom}"), nom)
        a.set(title=COURT[nom], xlabel="$n$", ylabel="RMSE sur $E[T^*]$" if nom == "conductivite" else "")
    sans_legende(*ax)
    h, _ = ax[0].get_legend_handles_labels()
    legende_bas(fig, h + [Line2D([], [], color="0.3", lw=0.8), Line2D([], [], color="0.3", lw=0.8, ls=":")],
                ["complet : $\\sigma/\\sqrt{n}$", "réduit 2/2 (mesuré)", "réduit 3/3 (mesuré)",
                 "$\\sqrt{\\mathrm{biais}^2 + \\sigma^2/n}$", "biais exact"], ncol=5)
    sauver(fig, "v_reduit_uq", bas=0.1)


def fig_apprentissage(r):
    fig, ax = plt.subplots(2, 2, figsize=(L, 2.35), sharex="col")
    for i, nom in enumerate(CAS):
        vr.tracer_apprentissage(ax[i, 0], extraire(r, f"app_{nom}"), nom)
        vr.tracer_temps(ax[i, 1], extraire(r, f"tps_{nom}"), nom)
        ax[i, 0].set(title=f"{COURT[nom]} : taille de l'apprentissage", ylabel="erreur")
        ax[i, 1].set(title=f"{COURT[nom]} : erreur selon $t$", ylabel="")
    for a in ax[0]:
        a.set_xlabel("")
    ax[1, 0].set_xlabel("matériaux d'apprentissage")
    h, _ = ax[0, 0].get_legend_handles_labels()
    legende_bas(fig, h, ["2/2 : moyenne", "2/2 : max", "3/3 : moyenne", "3/3 : max"], x=0.27, ncol=2)
    h, _ = ax[0, 1].get_legend_handles_labels()
    legende_bas(fig, h, ["projection $d_u = 2$", "réduit 2/3", "réduit 2/2", "tirets : max"], x=0.76, ncol=2)
    sauver(fig, "v_apprentissage", bas=0.13)


def bilan(s, m, r):
    """Erreurs sur E[T*] (sur T(t) pour le temps), par cas : {nom: [(libellé, valeur), ...]}, ordre fixe."""
    out = {}
    for nom in CAS:
        ref = extraire(m, f"ref_{nom}")
        prec_ref = abs(float(ref["gh_E"][9] - ref["gh_E"][-1])) if nom == "conductivite" else 0.0
        out[nom] = [
            ("Monte Carlo $n = 500$ : IC à 95 %", float(m[f"prod_{nom}_ic_eq"])),
            ("Monte Carlo $n = 500$ : écart réalisé", abs(float(m[f"prod_{nom}_moy_eq"]) - float(ref["E"]))),
            ("définition de $T$ (moyenne / $\\int u$)", float(s[f"espace_{nom}_biais_definition"])),
            ("réduit 2/2 : biais", abs(float(r[f"uq_{nom}_biais_22"]))),
            ("réduit 3/3 : biais", abs(float(r[f"uq_{nom}_biais_33"]))),
            ("espace, $N = 50$", float(s[f"espace_{nom}_dE50"])),
            ("temps, BDF (sur $T(t)$)", float(s[f"temps_{nom}_err_prod20"])),
            ("référence", prec_ref),
        ]
    return out


def fig_bilan(b):
    gauche, droite = 1e-8, 1e-1
    fig, ax = plt.subplots(1, 2, figsize=(L, 1.8), sharey=True)
    for a, nom in zip(ax, CAS):
        lab, val = zip(*b[nom])
        val = np.array(val)
        y = np.arange(len(val))[::-1]
        couleurs = ["0.45"] + [vs.COULEURS[nom]] * (len(val) - 1)    # l'IC du Monte Carlo sert d'étalon
        visibles = val > gauche
        a.barh(y[visibles], val[visibles] - gauche, left=gauche, height=0.62, color=np.array(couleurs)[visibles])
        a.axvline(val[0], color="0.45", lw=0.8, ls=":")
        for yi, v in zip(y, val):
            if v > gauche:
                a.text(v * 1.6, yi, f"{v:.1e}", va="center", fontsize=5.8)
            else:
                a.text(gauche * 1.6, yi, "exacte" if v == 0 else f"{v:.0e} (précision machine)", va="center", fontsize=5.8)
        a.set(xscale="log", xlim=(gauche, droite), title=COURT[nom], xlabel="erreur absolue sur $E[T^*]$")
        a.set_yticks(y, lab)
        a.set_ylim(-0.7, len(val) - 0.4)
        a.grid(True, axis="x", which="major", lw=0.3, color="0.85")
    sauver(fig, "v_bilan")


if __name__ == "__main__":
    SORTIE.mkdir(exist_ok=True)
    s, m, r = (np.load(RESULTATS / f"verif_{n}.npz") for n in ("solveur", "monte_carlo", "reduction"))
    for f, arg in ((fig_espace, s), (fig_temps, s), (fig_convergence_mc, m), (fig_production, m), (fig_references, m),
                   (fig_reduit_uq, r), (fig_apprentissage, r)):
        f(arg)
        print(f"{f.__name__} : OK")
    b = bilan(s, m, r)
    fig_bilan(b)
    print("fig_bilan : OK\n\nBilan d'erreur sur E[T*] :")
    for (lab, v1), (_, v2) in zip(*b.values()):
        print(f"  {lab:<45} conductivité {v1:9.1e}   source {v2:9.1e}")
