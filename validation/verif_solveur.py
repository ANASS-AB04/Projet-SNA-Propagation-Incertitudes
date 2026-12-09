"""Vérification de la solution déterministe sur les cas de production (conductivité OU source aléatoire).

Les scripts valid_*.py vérifient le code sur des solutions exactes simples. Ici, on mesure l'erreur numérique sur les
vrais cas (M = 3 zones, N = 50, matériaux tirés par main.py) et sur l'observable T :
    1. espace : ordre observé selon la position des interfaces, estimateur GCI à N = 50 (Roache, 1998) ;
    2. observable : T = h sum u_i (trapèze, production depuis la correction du biais) contre l'ancienne définition,
       la moyenne des noeuds, qui surestimait int_0^1 u dx de (N + 1) / N (+2 % pour N = 50) ;
    3. temps : erreur du BDF selon la tolérance rtol (production : 1e-6) ;
    4. cohérence transitoire / équilibre : |u(t) - u*| décroît en exp(lambda_1 t), lambda_1 = max spectre de A(nu).

Prérequis : python3 main.py (matériaux resultats/monte_carlo_*.npz).
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))                                    # rend les paquets importables
from chaleur.cas import CAS, M, N, nominale
from chaleur.modele import Chaleur1D
from chaleur.solveurs import transitoire, stationnaire
from validation.references import affine, gauss_hermite, sigma_log

RESULTATS = RACINE / "resultats"
NOMS = {"conductivite": "Conductivité aléatoire", "source": "Source aléatoire"}
COULEURS = {"conductivite": "C0", "source": "C1"}                  # un cas = une couleur, dans toutes les figures
t = np.linspace(0, 1, 51)                                          # instants de sortie de main.py
N_REF = 3 * 2**11 - 1                                              # référence : 6144 mailles, interfaces sur des noeuds
ALIGNES = [3 * 2**j - 1 for j in range(2, 9)]                      # N + 1 multiple de 3 : interfaces 1/3, 2/3 sur des noeuds
NON_ALIGNES = [5 * 2**j - 1 for j in range(2, 8)]                  # N + 1 non multiple de 3 : interfaces entre deux noeuds
RTOLS = [1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8]
RTOL_PROD = 1e-6                                                   # chaleur/solveurs.py


def trapeze(pb, u):
    """h sum_i u_i : formule des trapèzes pour int_0^1 u dx (u nul au bord), ordre 2."""
    return pb.h * np.sum(u, axis=-1)


def moyenne_noeuds(u):
    """Ancienne observable de production, corrigée depuis : moyenne des N noeuds intérieurs = (N + 1) / N x trapèze."""
    return np.mean(u, axis=-1)


def source_moyennee(x, nu):
    """Source par zone moyennée sur la maille duale [x_i - h/2, x_i + h/2] (correction possible, non utilisée en production)."""
    h = x[1] - x[0]
    bords = np.linspace(0, 1, M + 1)
    longueurs = np.clip(np.minimum(x[:, None] + h / 2, bords[None, 1:]) - np.maximum(x[:, None] - h / 2, bords[None, :-1]),
                        0, None)
    return longueurs @ nu / h


def probleme(nom, n, moyennee=False):
    if moyennee:
        return Chaleur1D(n, nominale, source_moyennee, u0=lambda x: np.sin(np.pi * x))
    return CAS[nom].probleme(n)


def materiaux(nom):
    return np.load(RESULTATS / f"monte_carlo_{nom}.npz")["nu"]


def materiau_contraste(nom):
    """Matériau de production le plus contrasté (même choix que presentation/figures.py)."""
    nus = materiaux(nom)
    return nus[np.argmax(np.ptp(np.log(nus), axis=1))]


def ordre(h, err):
    return np.polyfit(np.log(h), np.log(err), 1)[0]


def gci(f, r=2.0, Fs=1.25):
    """Estimateur d'erreur de Richardson / GCI (Roache, 1998) sur la grille la plus grossière.

    f = (grossier, moyen, fin), raffinement r constant : ordre observé p, erreur estimée et GCI sur le grossier.
    """
    p = np.log(abs(f[0] - f[1]) / abs(f[1] - f[2])) / np.log(r)
    e = abs(f[0] - f[1]) * r**p / (r**p - 1)
    return p, e, Fs * e


# ----------------------------------------------------------------------------------------------------------------------
def calculer_espace(nom):
    """Erreur sur T* = trapèze(u*) selon h, pour le matériau le plus contrasté ; GCI et erreurs statistiques à N = 50."""
    nu = materiau_contraste(nom)
    moy = nom == "source"                                          # source : référence avec la source moyennée (ordre 2)
    T_ref = trapeze(pb := probleme(nom, N_REF, moy), stationnaire(pb, nu))
    d = {"nu": nu, "T_ref": T_ref}

    def erreurs(famille, moyennee=False, observable=trapeze):
        out = []
        for n in famille:
            pb = probleme(nom, n, moyennee)
            u = stationnaire(pb, nu)
            out.append(abs((observable(pb, u) if observable is trapeze else observable(u)) - T_ref))
        return 1 / (np.array(famille) + 1), np.array(out)

    courbes = {"trap_al": erreurs(ALIGNES), "trap_nal": erreurs(NON_ALIGNES)}
    if nom == "conductivite":
        courbes["noeuds_al"] = erreurs(ALIGNES, observable=moyenne_noeuds)
    else:
        courbes["moy_al"] = erreurs(ALIGNES, moyennee=True)
        courbes["moy_nal"] = erreurs(NON_ALIGNES, moyennee=True)
    for k, (h, e) in courbes.items():
        d[f"h_{k}"], d[f"err_{k}"], d[f"ordre_{k}"] = h, e, ordre(h, e)

    # Production N = 50 : erreur vraie, Richardson / GCI sur N + 1 = 51, 102, 204
    f = [trapeze(pb := probleme(nom, n), stationnaire(pb, nu)) for n in (N, 2 * N + 1, 4 * N + 3)]
    d["gci_p"], d["gci_e"], d["gci"] = gci(f)
    d["err50"] = abs(f[0] - T_ref)
    pb50 = probleme(nom, N)
    d["err50_noeuds"] = abs(moyenne_noeuds(stationnaire(pb50, nu)) - T_ref)

    # Erreur de discrétisation sur les statistiques E[T*], sigma[T*] à N = 50 (référence : N_REF)
    def stats_T(pb, observable):
        resoudre = lambda v: observable(stationnaire(pb, v))
        if nom == "source":
            return affine(resoudre, CAS[nom].loi)[:2]
        return gauss_hermite(resoudre, 8, sigma_log(CAS[nom]))

    pb_ref = probleme(nom, N_REF, moy)
    E_ref, s_ref = stats_T(pb_ref, lambda u: trapeze(pb_ref, u))
    E50, s50 = stats_T(pb50, lambda u: trapeze(pb50, u))
    E50n, s50n = stats_T(pb50, moyenne_noeuds)
    d.update(E_ref=E_ref, s_ref=s_ref, dE50=abs(E50 - E_ref), ds50=abs(s50 - s_ref),
             dE50_noeuds=abs(E50n - E_ref), ds50_noeuds=abs(s50n - s_ref), biais_definition=abs(E50n - E50))
    return d


def calculer_temps(nom):
    """Erreur max_t |T(t) - T_ref(t)| du BDF selon rtol (atol = rtol 1e-3, comme en production), N = 50."""
    pb, nu = probleme(nom, N), materiau_contraste(nom)
    ref = trapeze(pb, transitoire(pb, nu, t, rtol=1e-12, atol=1e-15))
    err = np.array([np.max(np.abs(trapeze(pb, transitoire(pb, nu, t, rtol=r, atol=1e-3 * r)) - ref)) for r in RTOLS])
    # Robustesse : 20 matériaux de production à la tolérance de production
    err_prod = 0.0
    for v in materiaux(nom)[:20]:
        a = trapeze(pb, transitoire(pb, v, t))
        b = trapeze(pb, transitoire(pb, v, t, rtol=1e-12, atol=1e-15))
        err_prod = max(err_prod, np.max(np.abs(a - b)))
    return {"rtol": np.array(RTOLS), "err": err, "err_prod20": err_prod, "pente": ordre(np.array(RTOLS), err)}


def calculer_equilibre(nom):
    """|u(t) - u*|_h en semi-log : pente lambda_1(A(nu)), pour les matériaux à décroissance la plus lente et la plus rapide."""
    pb = probleme(nom, N)
    nus = materiaux(nom)
    lam1 = np.array([np.linalg.eigvalsh(pb.operateur(v)[0].toarray())[-1] for v in nus])
    choix = [np.argmax(lam1), np.argmin(lam1)] if nom == "conductivite" else [int(np.argmax(np.ptp(nus, axis=1)))]
    tf = np.linspace(0, 1, 101)
    d = {"t": tf, "lam1_tous": lam1, "choix": np.array(choix)}
    for j, i in enumerate(choix):
        u = transitoire(pb, nus[i], tf, rtol=1e-10, atol=1e-14)
        ecart = np.sqrt(pb.h) * np.linalg.norm(u - stationnaire(pb, nus[i]), axis=1)
        masque = tf >= 0.3                                         # le premier mode domine
        d[f"ecart_{j}"], d[f"nu_{j}"], d[f"lam1_{j}"] = ecart, nus[i], lam1[i]
        d[f"pente_{j}"] = np.polyfit(tf[masque], np.log(ecart[masque]), 1)[0]
    # Écart de main.py à t_f = 1 : max sur les 500 matériaux de |u(t_f) - u*|
    U = np.load(RESULTATS / f"monte_carlo_{nom}.npz")["u"]
    d["ecart_tf_main"] = max(np.max(np.abs(U[i, -1] - stationnaire(pb, v))) for i, v in enumerate(nus))
    return d


def verifier_operateur():
    """A(nu) symétrique définie négative pour les 500 matériaux ; spectre exact pour k = 1."""
    out = {}
    for nom in CAS:
        pb = probleme(nom, N)
        asym = lam_max = -np.inf
        for v in materiaux(nom):
            A = pb.operateur(v)[0].toarray()
            asym = max(asym, np.max(np.abs(A - A.T)))
            lam_max = max(lam_max, np.linalg.eigvalsh(A)[-1])
        out[nom] = (asym, lam_max)
    pb = probleme("source", N)                                     # k = 1
    j = np.arange(1, N + 1)
    exact = np.sort(-4 / pb.h**2 * np.sin(j * np.pi * pb.h / 2) ** 2)
    out["spectre_k1"] = np.max(np.abs(np.linalg.eigvalsh(pb.operateur(np.ones(M))[0].toarray()) - exact) / np.abs(exact))
    return out


# ----------------------------------------------------------------------------------------------------------------------
def guides(ax, h, err, ordres=(1, 2)):
    """Droites de pente 1 et 2, calées sous le premier point."""
    for p, style in zip(ordres, (":", "--")):
        ax.loglog(h, 0.5 * err[0] * (h / h[0]) ** p, "k" + style, lw=0.8, label=f"$h^{p}$")


def tracer_espace(ax, d, nom):
    """Couleur du cas : schéma de production ; gris : interfaces entre deux nœuds ; vert : source moyennée (correction)."""
    c = COULEURS[nom]
    styles = {"trap_al": ("o-", c, "trapèze, interfaces sur des nœuds"),
              "trap_nal": ("s-", "0.55", "trapèze, interfaces entre deux nœuds"),
              "noeuds_al": ("^--", c, "moyenne des nœuds (ancienne observable, corrigée)"),
              "moy_al": ("D-", "C2", "source moyennée, interfaces sur des nœuds"),
              "moy_nal": ("v--", "C2", "source moyennée, entre deux nœuds")}
    if nom == "source":
        styles["trap_al"] = ("o-", c, "source aux nœuds (production), sur des nœuds")
        styles["trap_nal"] = ("s-", "0.55", "source aux nœuds, entre deux nœuds")
    for k, (style, couleur, lab) in styles.items():
        if f"h_{k}" in d:
            ax.loglog(d[f"h_{k}"], d[f"err_{k}"], style, color=couleur, ms=4, lw=1.2,
                      label=f"{lab} (ordre {float(d[f'ordre_{k}']):.2f})")
    ax.loglog(1 / (N + 1), d["err50"], "*", color=c, mec="k", ms=12, zorder=5, label=f"production, $N = {N}$")
    guides(ax, d["h_trap_al"], d["err_trap_al"])
    ax.set(xlabel="$h$", ylabel="$|T^* - T^*_{\\mathrm{ref}}|$", title=f"{NOMS[nom]} : espace, $T^*$")
    ax.grid(True, which="major", lw=0.3, color="0.85")


def tracer_temps(ax, dt):
    for nom, d in dt.items():
        ax.loglog(d["rtol"], d["err"], "o-", ms=4, color=COULEURS[nom], label=f"{NOMS[nom]} (pente {float(d['pente']):.2f})")
    ax.axvline(RTOL_PROD, color="0.5", lw=0.8)
    ax.text(RTOL_PROD * 1.3, ax.get_ylim()[0] * 3, "production", fontsize=8, color="0.4")
    ax.set(xlabel="tolérance rtol du BDF", ylabel="$\\max_t |T(t) - T_{\\mathrm{ref}}(t)|$", title="Temps : erreur du BDF")
    ax.invert_xaxis()
    ax.grid(True, which="major", lw=0.3, color="0.85")
    ax.legend(fontsize=8)


def tracer_equilibre(ax, de):
    for nom, d in de.items():
        for j in range(len(d["choix"])):
            lab = {"conductivite": (" lente", " rapide")[j], "source": ""}[nom]
            lam, ecart, tf = float(d[f"lam1_{j}"]), d[f"ecart_{j}"], d["t"]
            ls = "-" if j == 0 else "-."
            ax.semilogy(tf, ecart, ls, color=COULEURS[nom], lw=1.4,
                        label=f"{NOMS[nom].split()[0]}{lab} : pente {float(d[f'pente_{j}']):.2f}, $\\lambda_1 = {lam:.2f}$")
            i = np.argmin(np.abs(tf - 0.5))
            ax.semilogy(tf, ecart[i] * np.exp(lam * (tf - tf[i])), "k:", lw=0.8)
    ax.set(xlabel="$t$", ylabel="$\\|u(t) - u^*\\|_h$", title="Transitoire vers équilibre : $e^{\\lambda_1 t}$ (pointillés)")
    ax.grid(True, which="major", lw=0.3, color="0.85")
    ax.legend(fontsize=7.5)


def aplatir(dico):
    """{nom: {cle: valeur}} -> {nom_cle: valeur}, pour np.savez."""
    return {f"{nom}_{k}": v for nom, d in dico.items() for k, v in d.items()}


if __name__ == "__main__":
    espace = {nom: calculer_espace(nom) for nom in CAS}
    temps = {nom: calculer_temps(nom) for nom in CAS}
    equil = {nom: calculer_equilibre(nom) for nom in CAS}
    op = verifier_operateur()

    for nom in CAS:
        d, dt, de = espace[nom], temps[nom], equil[nom]
        print(f"\n{CAS[nom].titre}\n  matériau le plus contrasté nu = {np.array2string(d['nu'], precision=2)}, "
              f"T*_ref (trapèze, N = {N_REF}) = {float(d['T_ref']):.8f}")
        print("  Espace, ordres observés : " + ", ".join(f"{k} = {float(d[f'ordre_{k}']):.2f}"
                                                      for k in ("trap_al", "trap_nal", "noeuds_al", "moy_al", "moy_nal")
                                                      if f"ordre_{k}" in d))
        print(f"  N = {N} : erreur vraie (trapèze) = {float(d['err50']):.1e} ; Richardson sur N + 1 = 51, 102, 204 : "
              f"ordre {float(d['gci_p']):.2f}, erreur estimée {float(d['gci_e']):.1e}, GCI = {float(d['gci']):.1e}")
        print(f"  N = {N} : erreur de l'ancienne observable (moyenne des nœuds, corrigée) = {float(d['err50_noeuds']):.1e}")
        print(f"  Statistiques à N = {N} : E[T*]_ref = {float(d['E_ref']):.6f}, sigma_ref = {float(d['s_ref']):.6f} | "
              f"trapèze : |dE| = {float(d['dE50']):.1e}, |dsigma| = {float(d['ds50']):.1e} | moyenne des nœuds : "
              f"|dE| = {float(d['dE50_noeuds']):.1e} (dont définition {float(d['biais_definition']):.1e}), "
              f"|dsigma| = {float(d['ds50_noeuds']):.1e}")
        print("  Temps, max_t |T - T_ref| : " + ", ".join(f"rtol {r:.0e} : {e:.1e}" for r, e in zip(dt["rtol"], dt["err"]))
              + f" ; à rtol = {RTOL_PROD:g} sur 20 matériaux : {dt['err_prod20']:.1e}")
        for j in range(len(de["choix"])):
            print(f"  Équilibre : nu = {np.array2string(de[f'nu_{j}'], precision=2)}, pente {de[f'pente_{j}']:.4f}, "
                  f"lambda_1 = {de[f'lam1_{j}']:.4f}")
        print(f"  lambda_1 sur les 500 matériaux : [{de['lam1_tous'].min():.2f}, {de['lam1_tous'].max():.2f}] ; "
              f"main.py : max |u(t_f) - u*| = {de['ecart_tf_main']:.1e}")
        print(f"  Opérateur : asymétrie max = {op[nom][0]:.1e}, plus grande valeur propre = {op[nom][1]:.2f}")

        if nom == "conductivite":
            assert abs(d["ordre_trap_al"] - 2) < 0.1, "interfaces sur des nœuds : ordre 2 attendu"
            assert abs(d["ordre_trap_nal"] - 1) < 0.15, "interfaces entre deux nœuds : ordre 1 attendu"
            assert abs(d["gci_p"] - 2) < 0.1 and d["err50"] < d["gci"], "GCI : l'erreur vraie doit être sous la borne"
            assert abs(d["ordre_noeuds_al"] - 1) < 0.15, "moyenne des nœuds : ordre 1 attendu (biais (N + 1) / N)"
        else:
            assert abs(d["ordre_trap_al"] - 1) < 0.15, "source aux nœuds : ordre 1 attendu"
            assert abs(d["ordre_moy_al"] - 2) < 0.1 and abs(d["ordre_moy_nal"] - 2) < 0.1, "source moyennée : ordre 2"
        assert dt["err"][RTOLS.index(RTOL_PROD)] < 1e-6 and dt["err_prod20"] < 1e-6, "BDF : erreur en temps trop grande"
        for j in range(len(de["choix"])):
            assert abs(de[f"pente_{j}"] / de[f"lam1_{j}"] - 1) < 0.02, "décroissance différente de exp(lambda_1 t)"
        assert op[nom][0] == 0 and op[nom][1] < 0, "A(nu) n'est pas symétrique définie négative"
    print(f"\nk = 1 : écart relatif au spectre exact -4/h^2 sin^2(j pi h / 2) = {op['spectre_k1']:.1e}")
    assert op["spectre_k1"] < 1e-10

    np.savez(RESULTATS / "verif_solveur.npz", **aplatir({f"espace_{n}": d for n, d in espace.items()}),
             **aplatir({f"temps_{n}": d for n, d in temps.items()}), **aplatir({f"equil_{n}": d for n, d in equil.items()}))

    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    tracer_espace(ax[0, 0], espace["conductivite"], "conductivite")
    tracer_espace(ax[0, 1], espace["source"], "source")
    for a in ax[0]:
        a.legend(fontsize=7.5)
    tracer_temps(ax[1, 0], temps)
    tracer_equilibre(ax[1, 1], equil)
    fig.tight_layout()
    fig.savefig(RESULTATS / "verif_solveur.png", dpi=150)
    print("\nVérification de la solution déterministe : OK")
    plt.show()
