"""Vérification du Monte Carlo sur les cas de production (conductivité OU source aléatoire), contre des références exactes.

valid_monte_carlo.py teste l'estimateur sur des cas jouets à une ou deux variables. Ici, on prend les vraies lois
(M = 3 zones, N = 50) et l'observable de production T = h sum_i u_i (trapèzes, chaleur.cas.temperature_moyenne) :
    1. références indépendantes du Monte Carlo : exacte par affinité (source), Gauss-Hermite tensorisée (conductivité) ;
    2. convergence de l'estimateur de E[T*] sur R répétitions indépendantes : RMSE en 1/sqrt(n), couverture de l'IC à
       95 %, distance de Kolmogorov-Smirnov de la loi empirique (borne DKW) ;
    3. run de production de main.py (500 tirages, graine 2026) : moyenne cumulée et écart normalisé à la référence.

Prérequis : python3 main.py (resultats/monte_carlo_*.npz). Durée : environ 2 min.
"""
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))                                    # rend les paquets importables
from chaleur.cas import CAS, M, temperature_moyenne
from chaleur.solveurs import transitoire, stationnaire
from chaleur.monte_carlo import tirer, monte_carlo, statistiques
from validation.references import affine, gauss_hermite, sigma_log

RESULTATS = RACINE / "resultats"
NOMS = {"conductivite": "Conductivité aléatoire", "source": "Source aléatoire"}
COULEURS = {"conductivite": "C0", "source": "C1"}
R, N_MAX = 200, 1000                                               # répétitions indépendantes, tirages par répétition
NS = np.unique(np.logspace(1, np.log10(N_MAX), 16).astype(int))
N_KS_REF = 100_000                                                 # échantillon de référence de la loi (conductivité)
Q_GH = np.arange(1, 13)                                            # noeuds de Gauss-Hermite par direction
BANDE = 1.96 * np.sqrt(0.95 * 0.05 / R)                            # fluctuation binomiale de la couverture sur R essais
BANDE_99 = 2.58 * np.sqrt(0.95 * 0.05 / R)                         # test sur n = N_MAX (les n d'une répétition sont corrélés)
R_EXACT = 10_000                                                   # source : couverture à n = 500 par la formule affine exacte


def T_etoile(pb):
    """Observable de production à l'équilibre : T* = h sum_i u*_i (trapèzes)."""
    return lambda nu: temperature_moyenne(stationnaire(pb, nu))


def distance_ks(echantillon, ref_triee):
    """sup |F_n - F_ref|, F_ref : fonction de répartition empirique d'un grand échantillon indépendant."""
    y = np.sort(echantillon)
    n = len(y)
    F = np.searchsorted(ref_triee, y, "right") / len(ref_triee)
    i = np.arange(1, n + 1)
    return max(np.max(i / n - F), np.max(F - (i - 1) / n))


# ----------------------------------------------------------------------------------------------------------------------
def calculer_references(nom, pb):
    """E et sigma exacts (ou quadrature) de T* et de T(t) ; contrôles de la référence elle-même."""
    cas = CAS[nom]
    d = {}
    t = np.load(RESULTATS / f"monte_carlo_{nom}.npz")["t"]
    precis = lambda nu: transitoire(pb, nu, t, rtol=1e-10, atol=1e-13)
    if nom == "source":
        E, s, Y0, g = affine(T_etoile(pb), cas.loi)
        _, _, U0, G = affine(precis, cas.loi)                      # trajectoires : U(s) = U0 + sum_m s_m G_m
        mc = np.load(RESULTATS / f"monte_carlo_{nom}.npz")
        U_aff = U0 + np.tensordot(mc["nu"], G, axes=1)
        d["err_affine"] = np.max(np.abs(U_aff - mc["u"]))          # main.py (rtol 1e-6) contre la formule affine
        gT, T0 = temperature_moyenne(G), temperature_moyenne(U0)
        d["E_t"], d["s_t"] = T0 + cas.loi.mean() * gT.sum(axis=0), cas.loi.std() * np.sqrt((gT**2).sum(axis=0))
        d["Y0"], d["g"] = Y0, g                                    # T*(s) = Y0 + s . g, pour la loi exacte
    else:
        sig = sigma_log(cas)
        gh = np.array([gauss_hermite(T_etoile(pb), q, sig) for q in Q_GH])
        d["gh_q"], d["gh_E"], d["gh_s"] = Q_GH, gh[:, 0], gh[:, 1]
        E, s = gh[-1]
        T_traj = lambda nu: temperature_moyenne(precis(nu))
        E5, s5 = gauss_hermite(T_traj, 5, sig)
        d["E_t"], d["s_t"] = gauss_hermite(T_traj, 6, sig)
        d["err_gh_t"] = max(np.max(np.abs(d["E_t"] - E5)), np.max(np.abs(d["s_t"] - s5)))
    d["E"], d["s"] = E, s
    return d


def calculer_convergence(nom, pb, ref, graine):
    """R répétitions indépendantes de N_MAX tirages (solveur réel) : RMSE, couverture et KS selon n."""
    cas = CAS[nom]
    debut = time.perf_counter()
    nus = tirer([cas.loi] * M, R * N_MAX, graine)
    Y = monte_carlo(T_etoile(pb), nus).reshape(R, N_MAX)
    if nom == "source":                                            # loi exacte : T* affine en s
        ref_ks = np.sort(ref["Y0"] + tirer([cas.loi] * M, 10**6, graine + 1) @ ref["g"])
    else:
        ref_ks = np.sort(monte_carlo(T_etoile(pb), tirer([cas.loi] * M, N_KS_REF, graine + 1)))
    S1, S2 = np.cumsum(Y, axis=1)[:, NS - 1], np.cumsum(Y**2, axis=1)[:, NS - 1]
    moy = S1 / NS
    ect = np.sqrt((S2 - S1**2 / NS) / (NS - 1))
    d = {"NS": NS,
         "rmse_moy": np.sqrt(np.mean((moy - ref["E"])**2, axis=0)),
         "rmse_ect": np.sqrt(np.mean((ect - ref["s"])**2, axis=0)),
         "couv": np.mean(np.abs(moy - ref["E"]) <= 1.96 * ect / np.sqrt(NS), axis=0),
         "ks": np.array([np.mean([distance_ks(Y[r, :n], ref_ks) for r in range(R)]) for n in NS]),
         "duree": time.perf_counter() - debut}
    if nom == "source":                                            # T* affine : R_EXACT répétitions sans résolution
        Yx = (ref["Y0"] + tirer([cas.loi] * M, R_EXACT * 500, graine + 2) @ ref["g"]).reshape(R_EXACT, 500)
        d["couv_exacte_500"] = np.mean(np.abs(Yx.mean(axis=1) - ref["E"]) <= 1.96 * Yx.std(axis=1, ddof=1) / np.sqrt(500))
    d["pente_moy"] = np.polyfit(np.log(NS), np.log(d["rmse_moy"]), 1)[0]
    d["pente_ect"] = np.polyfit(np.log(NS), np.log(d["rmse_ect"]), 1)[0]
    d["pente_ks"] = np.polyfit(np.log(NS), np.log(d["ks"]), 1)[0]
    return d


def calculer_production(nom, pb, ref):
    """Run de main.py : moyenne cumulée de T*, écart normalisé z(t) à la référence, diagnostic des tirages nu."""
    cas = CAS[nom]
    mc = np.load(RESULTATS / f"monte_carlo_{nom}.npz")
    nus, t, T = mc["nu"], mc["t"], temperature_moyenne(mc["u"])
    n = len(nus)
    T_eq = monte_carlo(T_etoile(pb), nus)
    k = np.arange(1, n + 1)
    cm = np.cumsum(T_eq) / k
    ect_c = np.sqrt(np.maximum(np.cumsum(T_eq**2) - k * cm**2, 0) / np.maximum(k - 1, 1))
    moy_t, ect_t, ic_t = statistiques(T)
    moy_eq, ect_eq, ic_eq = statistiques(T_eq)
    pos = t > 0                                                    # t = 0 : u0 commun, variance nulle
    return {"n": k, "cm": cm, "ic_c": 1.96 * ect_c / np.sqrt(k), "t": t,
            "z_t": np.where(pos, (moy_t - ref["E_t"]) / np.where(pos, ect_t / np.sqrt(n), 1), np.nan),
            "ratio_s": np.where(pos, ect_t / np.where(pos, ref["s_t"], 1), np.nan),
            "moy_eq": moy_eq, "ic_eq": ic_eq, "ect_eq": ect_eq, "z_eq": (moy_eq - ref["E"]) / (ect_eq / np.sqrt(n)),
            "nu_z": (nus.mean(axis=0) - cas.loi.mean()) / (cas.loi.std() / np.sqrt(n)),
            "nu_ks_p": np.array([stats.kstest(nus[:, m], cas.loi.cdf).pvalue for m in range(M)])}


# ----------------------------------------------------------------------------------------------------------------------
def grille(ax):
    ax.grid(True, which="major", lw=0.3, color="0.85")


def tracer_moyenne_cumulee(ax, d, ref, nom):
    """Moyenne cumulée du run de production, entonnoir théorique E +- 1.96 sigma / sqrt(n) autour de la référence."""
    n, E, s = d["n"], float(ref["E"]), float(ref["s"])
    m = n >= 10
    ax.fill_between(n[m], E - 1.96 * s / np.sqrt(n[m]), E + 1.96 * s / np.sqrt(n[m]), color="0.88",
                    label="référence ± 1,96 $\\sigma/\\sqrt{n}$")
    ax.axhline(E, color="k", lw=1, label=f"$E[T^*]$ référence = {E:.5f}")
    ax.semilogx(n[m], d["cm"][m], color=COULEURS[nom], lw=1.4, label="moyenne cumulée (graine 2026)")
    ax.set(xlabel="nombre de tirages $n$", ylabel="$\\bar T^*_n$",
           title=f"{NOMS[nom]} : run de production, $z = {float(d['z_eq']):+.2f}$")
    grille(ax)


def tracer_z(ax, dd):
    for nom, d in dd.items():
        ax.plot(d["t"][1:], d["z_t"][1:], "o-", ms=3, lw=1.2, color=COULEURS[nom], label=NOMS[nom])
    ax.axhspan(-1.96, 1.96, color="0.9", label="± 1,96 (IC à 95 %)")
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel="$t$", ylabel="$z(t) = (\\bar T - E[T]) / (\\hat\\sigma / \\sqrt{n})$",
           title="Run de production ($n = 500$) : écart normalisé")
    grille(ax)


def tracer_rmse(ax, dd):
    for nom, d in dd.items():
        c, s = COULEURS[nom], float(d["s"])
        ax.loglog(d["NS"], d["rmse_moy"], "o", ms=4, color=c, label=f"{NOMS[nom]} : moyenne (pente {float(d['pente_moy']):.2f})")
        ax.loglog(d["NS"], d["rmse_ect"], "s", ms=4, mfc="none", color=c,
                  label=f"{NOMS[nom]} : écart-type (pente {float(d['pente_ect']):.2f})")
        ax.loglog(d["NS"], s / np.sqrt(d["NS"]), "-", lw=0.9, color=c)
    ax.plot([], [], "k-", lw=0.9, label="$\\sigma / \\sqrt{n}$ (théorie, moyenne)")
    ax.set(xlabel="$n$", ylabel="RMSE sur $R$ répétitions", title=f"Convergence de l'estimateur, $T^*$ ($R = {R}$)")
    grille(ax)


def tracer_couverture(ax, dd):
    for nom, d in dd.items():
        ax.semilogx(d["NS"], d["couv"], "o-", ms=4, lw=1.2, color=COULEURS[nom], label=NOMS[nom])
    ax.axhspan(0.95 - BANDE, 0.95 + BANDE, color="0.9", label=f"0,95 ± fluctuation binomiale ($R = {R}$)")
    ax.axhline(0.95, color="k", lw=0.8)
    ax.set(xlabel="$n$", ylabel="fraction des IC contenant $E[T^*]$", ylim=(0.8, 1.0), title="Couverture de l'IC à 95 %")
    grille(ax)


def tracer_ks(ax, dd):
    ns = next(iter(dd.values()))["NS"]
    for nom, d in dd.items():
        ax.loglog(d["NS"], d["ks"], "o", ms=4, color=COULEURS[nom], label=f"{NOMS[nom]} (pente {float(d['pente_ks']):.2f})")
    ax.loglog(ns, np.sqrt(np.pi / 2) * np.log(2) / np.sqrt(ns), "k-", lw=0.9, label="$0{,}87/\\sqrt{n}$ (asymptotique)")
    ax.loglog(ns, np.sqrt(np.log(2 / 0.05) / (2 * ns)), "k--", lw=0.9, label="borne DKW à 95 %")
    ax.set(xlabel="$n$", ylabel="$E\\,\\sup_x |F_n(x) - F(x)|$", title="Loi de $T^*$ : distance de Kolmogorov-Smirnov")
    grille(ax)


def tracer_gauss_hermite(ax, d):
    q = d["gh_q"][:-1]
    ax.semilogy(q, np.abs(d["gh_E"][:-1] - d["gh_E"][-1]), "o-", ms=4, color=COULEURS["conductivite"], label="$E[T^*]$")
    ax.semilogy(q, np.abs(d["gh_s"][:-1] - d["gh_s"][-1]), "s--", ms=4, mfc="none", color=COULEURS["conductivite"],
                label="écart-type de $T^*$")
    ax.set(xlabel="nœuds par direction $q$ ($q^3$ résolutions)", ylabel=f"écart à $q = {int(d['gh_q'][-1])}$",
           title="Référence conductivité : Gauss-Hermite")
    grille(ax)


def tracer_ecart_type(ax, dd):
    n = len(next(iter(dd.values()))["n"])
    for nom, d in dd.items():
        ax.plot(d["t"][1:], d["ratio_s"][1:], "o-", ms=3, lw=1.2, color=COULEURS[nom], label=NOMS[nom])
    ax.axhspan(1 - 1.96 / np.sqrt(2 * (n - 1)), 1 + 1.96 / np.sqrt(2 * (n - 1)), color="0.9",
               label="1 ± 1,96 / $\\sqrt{2(n-1)}$ (loi normale)")
    ax.axhline(1, color="k", lw=0.8)
    ax.set(xlabel="$t$", ylabel="$\\hat\\sigma(t) / \\sigma_{\\mathrm{ref}}(t)$", title="Run de production : écart-type")
    grille(ax)


def aplatir(dico):
    return {f"{nom}_{k}": v for nom, d in dico.items() for k, v in d.items()}


if __name__ == "__main__":
    refs, conv, prod = {}, {}, {}
    for k, (nom, cas) in enumerate(CAS.items()):
        print(f"\n{cas.titre}")
        pb = cas.probleme()
        refs[nom] = calculer_references(nom, pb)
        conv[nom] = calculer_convergence(nom, pb, refs[nom], graine=1000 + 10 * k)
        conv[nom]["s"] = refs[nom]["s"]
        prod[nom] = calculer_production(nom, pb, refs[nom])
        r, c, p = refs[nom], conv[nom], prod[nom]

        print(f"  Référence : E[T*] = {r['E']:.8f}, écart-type = {r['s']:.8f}")
        if nom == "source":
            print(f"  Affinité : max |u(main.py) - U0 - sum s_m G_m| sur les 500 trajectoires = {r['err_affine']:.1e}")
            assert r["err_affine"] < 1e-5, "les trajectoires de main.py ne sont pas affines en s"
        else:
            e_gh = np.abs(r["gh_E"] - r["gh_E"][-1])
            print("  Gauss-Hermite, |E_q - E_12| : " + ", ".join(f"q = {q} : {e:.0e}" for q, e in zip(Q_GH[:-1], e_gh[:-1])))
            print(f"  Gauss-Hermite sur T(t) : |q = 6 - q = 5| = {r['err_gh_t']:.1e}")
            assert e_gh[Q_GH == 10][0] < 1e-12 and abs(r["gh_s"][-3] - r["gh_s"][-1]) < 1e-12, "quadrature non convergée"
            assert r["err_gh_t"] < 1e-6, "quadrature en temps non convergée"
        print(f"  Convergence ({R} x {N_MAX} résolutions, {c['duree']:.0f} s) : pentes RMSE moyenne {c['pente_moy']:.3f}, "
              f"écart-type {c['pente_ect']:.3f}, KS {c['pente_ks']:.3f}")
        print("  Couverture de l'IC à 95 % : " + ", ".join(f"n = {n} : {v:.2f}" for n, v in zip(NS, c["couv"])))
        dans = abs(c["couv"][-1] - 0.95) <= BANDE_99
        print(f"  n < 100 : couverture moyenne {c['couv'][NS < 100].mean():.3f} (IC asymptotique) ; n >= 100 : dans "
              f"[{c['couv'][NS >= 100].min():.3f}, {c['couv'][NS >= 100].max():.3f}] ; n = {N_MAX} : {c['couv'][-1]:.3f} "
              f"(bande à 99 % : 0,95 ± {BANDE_99:.3f})")
        if nom == "source":
            b = 2.58 * np.sqrt(0.95 * 0.05 / R_EXACT)
            print(f"  Couverture à n = 500 sur {R_EXACT} répétitions (formule affine) : {c['couv_exacte_500']:.4f} (0,95 ± {b:.4f})")
            assert abs(c["couv_exacte_500"] - 0.95) <= b, "IC à 95 % biaisé"

        print(f"  Run de production (n = 500) : E[T*] MC = {p['moy_eq']:.5f} ± {p['ic_eq']:.5f}, écart à la référence = "
              f"{p['moy_eq'] - r['E']:+.1e}, z = {p['z_eq']:+.2f} ; max_t |z(t)| = {np.nanmax(np.abs(p['z_t'])):.2f}")
        print(f"  Tirages nu : z des moyennes = {np.array2string(p['nu_z'], precision=2)}, "
              f"p-valeurs KS = {np.array2string(p['nu_ks_p'], precision=3)}")
        assert -0.6 < c["pente_moy"] < -0.4 and -0.6 < c["pente_ect"] < -0.4, "pas de convergence en 1/sqrt(n)"
        assert dans, f"couverture de l'IC hors de la bande binomiale à n = {N_MAX}"
        assert np.nanmax(np.abs(p["z_t"])) < 4 and abs(p["z_eq"]) < 4, "run de production incompatible avec la référence"

    np.savez(RESULTATS / "verif_monte_carlo.npz", **aplatir({f"ref_{n}": d for n, d in refs.items()}),
             **aplatir({f"conv_{n}": d for n, d in conv.items()}), **aplatir({f"prod_{n}": d for n, d in prod.items()}))

    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
    tracer_moyenne_cumulee(ax[0, 0], prod["conductivite"], refs["conductivite"], "conductivite")
    tracer_moyenne_cumulee(ax[0, 1], prod["source"], refs["source"], "source")
    tracer_z(ax[0, 2], prod)
    tracer_rmse(ax[1, 0], conv)
    tracer_couverture(ax[1, 1], conv)
    tracer_ks(ax[1, 2], conv)
    for a in ax.flat:
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTATS / "verif_monte_carlo.png", dpi=150)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    tracer_gauss_hermite(ax[0], refs["conductivite"])
    tracer_ecart_type(ax[1], prod)
    for a in ax:
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTATS / "verif_monte_carlo_references.png", dpi=150)
    print("\nVérification du Monte Carlo : OK")
    plt.show()
