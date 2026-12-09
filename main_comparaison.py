"""Comparaison des modèles réduits (POD et/ou PINN) au modèle complet et au problème continu.

    python main_comparaison.py --cas conductivite --methode les_deux      # tous les tirages de la référence
    python main_comparaison.py --cas source --methode pod --n 14           # 2^14 premiers tirages (essai)
    python main_comparaison.py --cas source --figure                       # figure seule, depuis le .npz

Prérequis : main.py (POD), main_reference.py (tirages de la référence), main_pinn.py (PINN).
A. Champs, sur les 2^10 premiers matériaux de la référence (jamais vus par la POD ni par les PINN) : erreurs L2 et
   Linf en x puis en t, contre le modèle complet (N = 50, exact en temps) et contre le problème continu
   (validation/solutions_exactes.py). Le modèle complet est lui-même comparé au continu.
B. Propagation d'incertitude, sur les n premiers tirages de la référence ; le modèle complet est recalculé sur les
   mêmes tirages (comparaison appariée : l'écart ne vient que du modèle réduit) :
   - biais de E[T(t)] et de sigma[T(t)], avec l'IC à 95 % de la différence appariée ; E[u], sigma[u] en (x, t) ;
   - lois de T(t) et de T* : W1, W2, KS exacts entre échantillons (chaleur/metriques.py) ;
   - erreurs par matériau : moyenne, quantile à 99 % et max sur les n tirages ;
   - T* contre sa valeur exacte (formule fermée du problème continu), qui sépare l'erreur de discrétisation.
Écrit resultats/comparaison_{cas}.npz et resultats/comparaison_{cas}.png.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from chaleur.solveurs_jax import ChaleurJAX, appareil                  # float64 de JAX : en premier
from chaleur import metriques as met
from chaleur.cas import CAS, temperature_moyenne
from reduction.modeles import charger_modele
from validation.solutions_exactes import reference_continue, donnees_par_zone, T_equilibre_exact

dossier = Path(__file__).resolve().parent / "resultats"
COULEURS = {"pod": "C0", "pinn": "C1"}


def resume(v):
    return f"{v.mean():.1e} / {np.quantile(v, 0.99):.1e} / {v.max():.1e}"


def champs(nom, modeles, nus, t, pb):
    """Volet A : erreurs de champ (moyenne, max sur les matériaux) contre le complet et contre le continu."""
    debut = time.perf_counter()
    U_c, ue_c = ChaleurJAX(pb, t).trajectoires(nus, paquet=256)
    U_k, ue_k, methode = reference_continue(nom, nus, pb.x, t)
    print(f"\nA. Champs sur {len(nus)} matériaux (continu : {methode} ; équilibre exact) "
          f"[{time.perf_counter() - debut:.0f} s]")
    paires = {"complet / continu": (U_c, ue_c, U_k, ue_k)}
    for m, mod in modeles.items():
        U_m, ue_m = mod.trajectoires(nus, t), mod.equilibres(nus)
        paires[f"{m} / complet"] = (U_m, ue_m, U_c, ue_c)
        paires[f"{m} / continu"] = (U_m, ue_m, U_k, ue_k)
    res = {k: met.erreurs_champs(U, U_r, pb.h, t, ue, ue_r) for k, (U, ue, U_r, ue_r) in paires.items()}
    cles = list(next(iter(res.values())))
    print(f"  {'(moyenne / max)':20s}" + "".join(f"{k:>23s}" for k in cles))
    for k, r in res.items():
        print(f"  {k:20s}" + "".join(f"{f'{a:.1e} / {b:.1e}':>23s}" for a, b in r.values()))
    return res


def lois(nom, modeles, nus, t, pb, paquet, ref):
    """Volet B : modèles et complet sur les mêmes tirages, par paquets ; statistiques, lois, erreurs par matériau."""
    mod_c = ChaleurJAX(pb, t)
    n, h = len(nus), pb.h
    noms = ["complet", *modeles]
    T = {k: np.empty((n, len(t))) for k in noms}
    Teq = {k: np.empty(n) for k in noms}
    S = {k: [0.0, 0.0, 0.0, 0.0] for k in noms}                      # sommes des écarts au centre (champs, u*)
    par_mat = {m: [] for m in modeles}
    debut = time.perf_counter()
    for i in range(0, n, paquet):
        lot = nus[i:i + paquet]
        sorties = {"complet": mod_c.trajectoires(lot, paquet=min(paquet, 4096))}
        for m, mod in modeles.items():
            sorties[m] = (mod.trajectoires(lot, t), mod.equilibres(lot))
        for k, (U, ue) in sorties.items():
            T[k][i:i + len(lot)], Teq[k][i:i + len(lot)] = temperature_moyenne(U), temperature_moyenne(ue)
            D, De = U - ref["E_u"], ue - ref["E_ueq"]
            for j, v in enumerate((D.sum(0), (D**2).sum(0), De.sum(0), (De**2).sum(0))):
                S[k][j] = S[k][j] + v
        for m in modeles:
            par_mat[m].append(met.erreurs_par_materiau(*sorties[m][:1], sorties["complet"][0], h, t,
                                                       sorties[m][1], sorties["complet"][1]))
    duree = time.perf_counter() - debut
    par_mat = {m: {k: np.concatenate([d[k] for d in L]) for k in L[0]} for m, L in par_mat.items()}

    # Cohérence : le complet recalculé redonne la référence (mêmes tirages, même calcul)
    e_ref = np.abs(Teq["complet"] - ref["T_eq"][:n]).max()
    print(f"\nB. Propagation d'incertitude sur {n} tirages de la référence [{duree:.0f} s] ; "
          f"complet recalculé / référence : max |dT*| = {e_ref:.0e}")
    assert e_ref < 1e-12

    st = {}
    for k in noms:
        (E, sd), (Ee, sde) = met.moyenne_ecart_type(T[k]), met.moyenne_ecart_type(Teq[k])
        E_u, sd_u = ref["E_u"] + S[k][0] / n, np.sqrt(np.maximum(S[k][1] - S[k][0]**2 / n, 0) / (n - 1))
        E_ue = ref["E_ueq"] + S[k][2] / n
        sd_ue = np.sqrt(np.maximum(S[k][3] - S[k][2]**2 / n, 0) / (n - 1))
        st[k] = dict(E_T=E, sd_T=sd, E_Teq=Ee, sd_Teq=sde, E_u=E_u, sd_u=sd_u, E_ueq=E_ue, sd_ueq=sd_ue)
    c = st["complet"]
    k_, f_ = donnees_par_zone(CAS[nom], nus)
    T_exact = T_equilibre_exact(k_, f_)
    e_disc = Teq["complet"] - T_exact
    print(f"  Complet / continu, T* (discrétisation N = 50) : biais E = {e_disc.mean():+.1e}, "
          f"|erreur| moyenne / 99 % / max = {resume(np.abs(e_disc))}")
    res = {"complet": dict(T_exact=T_exact, e_disc=e_disc)}
    for m in modeles:
        s = st[m]
        dT, dTe = T[m] - T["complet"], Teq[m] - Teq["complet"]
        ic = 1.96 * met.moyenne_ecart_type(dT)[1] / np.sqrt(n)
        ic_e = 1.96 * dTe.std(ddof=1) / np.sqrt(n)
        W1 = np.array([met.wasserstein(T[m][:, j], T["complet"][:, j]) for j in range(1, len(t))])
        W2 = np.array([met.wasserstein(T[m][:, j], T["complet"][:, j], 2) for j in range(1, len(t))])
        KS = np.array([met.kolmogorov_smirnov(T[m][:, j], T["complet"][:, j]) for j in range(1, len(t))])
        d_eq = met.distances_lois(Teq[m], Teq["complet"], c["sd_Teq"])
        stats_err = {"E[T(t)]": met.erreurs_statistique(s["E_T"], c["E_T"], t),
                     "sigma[T(t)]": met.erreurs_statistique(s["sd_T"], c["sd_T"], t),
                     "E[u](x, t)": met.erreurs_statistique(s["E_u"], c["E_u"], t, h),
                     "sigma[u](x, t)": met.erreurs_statistique(s["sd_u"], c["sd_u"], t, h)}
        print(f"\n  {modeles[m]}")
        print(f"    E[T*] : {s['E_Teq']:.6f} contre {c['E_Teq']:.6f} (complet) et {T_exact.mean():.6f} (continu) ; "
              f"biais apparié {s['E_Teq'] - c['E_Teq']:+.1e} ± {ic_e:.0e}, sigma[T*] {s['sd_Teq']:.6f} / {c['sd_Teq']:.6f}")
        print(f"    biais de E[T(t)] : max_t {np.abs(s['E_T'] - c['E_T']).max():.1e} (IC apparié ≤ {ic.max():.0e}), "
              f"significatif (|z| > 1.96) sur {np.mean(np.abs(s['E_T'] - c['E_T'])[1:] > ic[1:]):.0%} des instants")
        for k2, e in stats_err.items():
            print(f"    {k2:15s} : Linf {e['Linf']:.1e} (rel. {e['Linf rel.']:.1e}), L2 {e['L2']:.1e} (rel. {e['L2 rel.']:.1e})")
        print(f"    lois de T(t), max sur t > 0 : W1/sigma {np.max(W1 / c['sd_T'][1:]):.1e}, W2/sigma "
              f"{np.max(W2 / c['sd_T'][1:]):.1e}, KS {KS.max():.1e} ; T* : W1/sigma {d_eq['W1/sigma']:.1e}, "
              f"W2/sigma {d_eq['W2'] / c['sd_Teq']:.1e}, KS {d_eq['KS']:.1e}")
        print(f"    par matériau (moyenne / 99 % / max sur {n}) :")
        for k2, v in par_mat[m].items():
            print(f"      {k2:24s} {resume(v)}")
        print(f"      {'abs. |T* - T*_continu|':24s} {resume(np.abs(Teq[m] - T_exact))}")
        res[m] = dict(stats=s, stats_err=stats_err, W1=W1, W2=W2, KS=KS, lois_eq=d_eq, ic_E_T=ic, ic_E_Teq=ic_e,
                      par_materiau=par_mat[m], dTeq=dTe, dTeq_continu=Teq[m] - T_exact)
    res["complet"].update(stats=c, J=np.array([met.integrale_J(T["complet"][:, j]) for j in range(1, len(t))]))
    return res


def repartition(a, e, **kw):
    """Fonction de répartition empirique de |e|, tracée sur 2000 quantiles (extrêmes compris)."""
    e = np.sort(np.abs(e))
    i = np.unique(np.linspace(0, len(e) - 1, 2000).astype(int))
    a.semilogx(e[i], (i + 1) / len(e), **kw)


def tracer(res, modeles, t, n, fichier, titre):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    c = res["complet"]["stats"]
    for m, mod in modeles.items():
        r = res[m]
        l, = ax[0].semilogy(t[1:], np.abs(r["stats"]["E_T"] - c["E_T"])[1:], color=COULEURS[m], label=f"{mod}")
        ax[0].semilogy(t[1:], r["ic_E_T"][1:], ":", color=COULEURS[m], lw=1)
        ax[1].semilogy(t[1:], r["W1"] / c["sd_T"][1:], color=COULEURS[m], label=f"{mod}")
        repartition(ax[2], r["dTeq_continu"], color=COULEURS[m], label=f"{mod}")
        repartition(ax[2], r["dTeq"], color=COULEURS[m], ls=":", lw=1)
    ax[0].semilogy(t[1:], 1.96 * c["sd_T"][1:] / np.sqrt(500), "--", color="0.5", lw=1,
                   label="IC 95 % d'un Monte Carlo à 500 tirages")
    ax[0].set(xlabel="$t$", ylabel="$|E_{réduit}[T] - E_{complet}[T]|$",
              title=f"Biais de $E[T(t)]$ (apparié, {n} tirages ;\npointillés : IC 95 % de la différence)")
    ax[1].semilogy(t[1:], np.sqrt(2 / np.pi) * res["complet"]["J"] / c["sd_T"][1:] / np.sqrt(500), "--", color="0.5",
                   lw=1, label="$E[W_1]/\\sigma$ d'un Monte Carlo à 500 tirages")
    ax[1].set(xlabel="$t$", ylabel="$W_1/\\sigma$", title="Loi de $T(t)$ : distance de Wasserstein $W_1/\\sigma$")
    repartition(ax[2], res["complet"]["e_disc"], color="0.3", ls="--", label="complet ($N = 50$)")
    ax[2].set_xlim(left=1e-7)
    ax[2].set(xlabel="$|T^* - T^*_{exact}|$ par matériau", ylabel="fraction des matériaux (répartition)",
              title="Erreur par matériau sur $T^*$ contre le continu exact\n(pointillés : contre le modèle complet)")
    for a in ax:
        a.legend(fontsize=8)
        a.grid(alpha=0.3, which="both", lw=0.4)
    fig.suptitle(titre)
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


def redessiner(nom, cas):
    """Refait la figure depuis resultats/comparaison_{nom}.npz, sans recalcul."""
    d = np.load(dossier / f"comparaison_{nom}.npz", allow_pickle=True)
    modeles = dict(zip(d["methodes"].tolist(), d["modeles"].tolist()))
    tracer(d["lois"].item(), modeles, d["t"], int(d["n"]), dossier / f"comparaison_{nom}.png", cas.titre)
    print(f"{dossier / f'comparaison_{nom}.png'} redessinée")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Comparaison POD / PINN au modèle complet et au problème continu.")
    p.add_argument("--cas", choices=list(CAS), required=True)
    p.add_argument("--methode", choices=["pod", "pinn", "les_deux"], default="les_deux")
    p.add_argument("--n", type=int, default=None, help="log2 du nombre de tirages de la référence (défaut : tous)")
    p.add_argument("--n-champs", type=int, default=10, help="log2 du nombre de matériaux du volet A (défaut 10)")
    p.add_argument("--paquet", type=int, default=12, help="log2 de la taille des paquets (défaut 12)")
    p.add_argument("--dims", type=int, nargs=2, default=(2, 2), metavar=("D_U", "D_NU"), help="dimensions de la POD")
    p.add_argument("--figure", action="store_true", help="refait seulement la figure depuis le .npz existant")
    args = p.parse_args()
    nom, cas = args.cas, CAS[args.cas]
    if args.figure:
        redessiner(nom, cas)
        raise SystemExit
    print(f"{cas.titre} — {appareil()}")

    f_ref = dossier / f"reference_{nom}.npz"
    if not f_ref.exists():
        raise FileNotFoundError(f"{f_ref.name} : lancer d'abord python main_reference.py --cas {nom}")
    ref = dict(np.load(f_ref))
    methodes = ["pod", "pinn"] if args.methode == "les_deux" else [args.methode]
    modeles = {m: charger_modele(m, nom, **({"d_u": args.dims[0], "d_nu": args.dims[1]} if m == "pod" else {}))
               for m in methodes}
    pb, t = cas.probleme(), ref["t"]
    n = len(ref["nu"]) if args.n is None else min(2**args.n, len(ref["nu"]))
    nus = ref["nu"][:n]

    res_A = champs(nom, modeles, nus[:2**args.n_champs], t, pb)
    res_B = lois(nom, modeles, nus, t, pb, 2**args.paquet, ref)
    np.savez(dossier / f"comparaison_{nom}.npz", t=t, n=n, methodes=methodes, modeles=[str(m) for m in modeles.values()],
             champs=np.array(res_A, dtype=object), lois=np.array(res_B, dtype=object))
    tracer(res_B, {m: str(v) for m, v in modeles.items()}, t, n, dossier / f"comparaison_{nom}.png", cas.titre)
    plt.show()
