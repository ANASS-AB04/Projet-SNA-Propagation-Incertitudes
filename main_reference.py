"""Monte Carlo de référence en JAX (CPU ou GPU) : n_ref = 2^20 tirages par cas, et convergence du Monte Carlo vers elle.

    python main_reference.py                                              # les deux cas (≈ 20 min par cas sur CPU 8 cœurs)
    python main_reference.py --cas source --n-ref 14 --n-max 12 -R 5      # essai rapide (écrase le .npz du cas !)
    python main_reference.py --figure                                     # figures seules, depuis les .npz
    python main_reference.py --cas source --N 101 --sans-convergence     # autre maillage : reference_source_N101.npz

Modèle complet exact en temps (chaleur/solveurs_jax.py) : même maillage et mêmes instants que main.py, tirages
indépendants des siens (graine 20261209). Les tirages ne dépendent pas du maillage (--N) : les références de deux
maillages sont appariées (nombres aléatoires communs), leur écart est peu bruité. Pour chaque cas :
    1. contrôle du modèle JAX contre le solveur de production (opérateur, BDF serré, équilibre) ;
    2. référence : moyenne et écart-type de T(t), de T* et des champs u(x, t), u*(x) ; fonctions quantiles de T(t), de
       T* et de u en x = 1/6, 1/2, 5/6 ; tirages nu et valeurs de T* conservés pour les comparaisons appariées ;
    3. validation de la référence par les valeurs exactes de validation/references.py (affinité en source,
       Gauss-Hermite en conductivité) : écarts réduits z ;
    4. convergence : R répétitions indépendantes de n = 2^6, 2^8, ..., 2^n_max tirages (préfixes emboîtés), contre la
       référence ; chaque erreur est comparée à sa prédiction asymptotique (TCL ; pont brownien pour W1 et KS).
Écrit resultats/reference_{cas}.npz et resultats/reference_{cas}.png (suffixe _N<N> hors du maillage de production ;
--sans-convergence omet l'étude 4, qui ne dépend pas du maillage).
"""
import argparse
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

from chaleur.solveurs_jax import ChaleurJAX, appareil                  # active le float64 de JAX : en premier
import jax
import jax.numpy as jnp

from chaleur import metriques as met
from chaleur.cas import CAS, M, N, avertir_maillage, suffixe_maillage, temperature_moyenne
from chaleur.monte_carlo import tirer
from chaleur.solveurs import transitoire, stationnaire
from validation.references import reference as reference_exacte

t = np.linspace(0, 1, 51)                                          # instants de main.py
X_POINTS = np.array([1 / 6, 1 / 2, 5 / 6])                         # milieux des zones : lois ponctuelles de u
T_LOIS = (0.02, 0.04, 0.1, 0.2, 0.5, 1.0)                          # instants des lois ponctuelles
L = 2**14                                                          # niveaux des fonctions quantiles stockées
BLOC = 2**6                                                        # plus petite taille de l'étude de convergence
dossier = Path(__file__).resolve().parent / "resultats"


def interpolation(x, points):
    """Matrice P (len(points), N) de l'interpolation linéaire entre noeuds : u(points) ≈ P u."""
    P = np.zeros((len(points), len(x)))
    for k, p in enumerate(points):
        i = np.searchsorted(x, p) - 1
        w = (p - x[i]) / (x[i + 1] - x[i])
        P[k, i], P[k, i + 1] = 1 - w, w
    return P


def chaine(mod, P, i_lois, bloc, centre, centre_eq):
    """Calcul par paquet, sur l'appareil : T(t), T*, u aux points (instants i_lois et équilibre) et sommes par blocs
    de `bloc` tirages des écarts (u - centre) et de leurs carrés. Le champ complet ne quitte jamais l'appareil."""
    P, centre, centre_eq = jnp.asarray(P), jnp.asarray(centre), jnp.asarray(centre_eq)

    @jax.jit
    def f(nus):
        U, u_eq = mod.resoudre(nus)
        n = nus.shape[0]
        pts = jnp.concatenate([jnp.einsum("ntj,kj->nkt", U[:, i_lois], P), (u_eq @ P.T)[..., None]], axis=-1)
        D, D_eq = U - centre, u_eq - centre_eq
        blocs = lambda X: X.reshape(n // bloc, bloc, *X.shape[1:]).sum(axis=1)
        return (temperature_moyenne(U), temperature_moyenne(u_eq), pts,
                blocs(D), blocs(D**2), blocs(D_eq), blocs(D_eq**2))
    return f


def echantillonner(f, nus, paquet):
    """Applique la chaîne f par paquets de taille fixe (une compilation) et concatène les sorties (numpy)."""
    assert len(nus) % paquet == 0, "n doit être un multiple de la taille des paquets"
    morceaux = [jax.device_get(f(jnp.asarray(nus[i:i + paquet]))) for i in range(0, len(nus), paquet)]
    return [np.concatenate(z) for z in zip(*morceaux)]


def moments(S1, S2, n, centre):
    """Moyenne et écart-type sans biais à partir des sommes S1, S2 des écarts au centre et de leurs carrés."""
    return centre + S1 / n, np.sqrt(np.maximum(S2 - S1**2 / n, 0.0) / (n - 1))


def controler(mod, pb, cas):
    """Modèle JAX contre le solveur de production sur 3 matériaux : la même discrétisation, exacte en temps."""
    nus = tirer([cas.loi] * M, 3, 1)
    e_A = max(np.abs(np.asarray(mod.operateur(nu)[0]) - pb.operateur(nu)[0].toarray()).max() for nu in nus)
    U, u_eq = mod.trajectoires(nus, paquet=len(nus))
    e_U = max(np.abs(U[i] - transitoire(pb, nu, t, rtol=1e-11, atol=1e-13)).max() for i, nu in enumerate(nus))
    e_eq = max(np.abs(u_eq[i] - stationnaire(pb, nu)).max() for i, nu in enumerate(nus))
    print(f"  Contrôle sur 3 matériaux : |A_jax - A| = {e_A:.0e}, |u_jax - BDF(rtol 1e-11)| = {e_U:.0e}, "
          f"|u*_jax - spsolve| = {e_eq:.0e}")
    assert e_A <= 1e-10 * np.abs(pb.operateur(nus[0])[0]).max() and e_U < 1e-8 and e_eq < 1e-12


def valider(mod, nom, E, sd, kurt, n):
    """Référence Monte Carlo contre les valeurs exactes de T(t) et T* : écarts réduits sur la moyenne et l'écart-type.

    z_E = (E_n - E) / (sigma / sqrt n) ; z_sigma = (sigma_n - sigma) / (sigma sqrt((kurt - 1) / (4 n))) (delta méthode).
    """
    def T_un(nu):
        U, u_eq = mod.resoudre(jnp.asarray(nu, dtype=float)[None])
        return np.append(np.asarray(temperature_moyenne(U[0])), float(temperature_moyenne(u_eq[0])))

    E_ex, sd_ex = reference_exacte(nom, T_un, q=8)
    z_E = (E[1:] - E_ex[1:]) / (sd[1:] / np.sqrt(n))                  # t = 0 exclu : T(0) déterministe
    z_sd = (sd[1:] - sd_ex[1:]) / (sd[1:] * np.sqrt((kurt[1:] - 1) / (4 * n)))
    methode = "affinité (exacte)" if nom == "source" else "Gauss-Hermite q = 8"
    print(f"  Validation contre {methode} : E[T*] = {E[-1]:.8f} (exact {E_ex[-1]:.8f}, z = {z_E[-1]:+.2f}), "
          f"sigma[T*] = {sd[-1]:.8f} (exact {sd_ex[-1]:.8f}, z = {z_sd[-1]:+.2f}) ; "
          f"max sur t de |z_E| = {np.abs(z_E[:-1]).max():.2f}, de |z_sigma| = {np.abs(z_sd[:-1]).max():.2f}")
    assert abs(E[0] - E_ex[0]) < 1e-13 and np.abs(z_E).max() < 5 and np.abs(z_sd).max() < 5
    return E_ex, sd_ex, z_E, z_sd


def convergence(f, cas, graines, tailles, paquet, ref):
    """Erreurs des estimateurs Monte Carlo à n tirages contre la référence, sur R répétitions indépendantes.

    Toutes normalisées : moments par l'écart-type de référence (de T* ; ||sigma||_L2 pour les fonctions de t et les
    champs), W1 par sigma[T*], KS sans dimension. Renvoie un dict nom -> tableau (R, len(tailles)).
    """
    h, n_ref = ref["h"], len(ref["T_eq"])
    T_eq_tri = np.sort(ref["T_eq"])
    noms = ["E[T*]", "sigma[T*]", "E[T(t)] L2_t", "E[T(t)] Linf_t", "E[u] L2_xt", "sigma[u] L2_xt",
            "W1(T*)", "W2(T*)", "KS(T*)"]
    err = {k: np.zeros((len(graines), len(tailles))) for k in noms}
    s_Teq, n_sT, n_su = ref["sd_Teq"], met.norme_t(ref["sd_T"], t), met.norme_xt(ref["sd_u"], h, t)
    for r, g in enumerate(graines):
        T, T_eq, _, S1, S2, _, _ = echantillonner(f, tirer([cas.loi] * M, tailles[-1], g), paquet)
        for i, n in enumerate(tailles):
            E_u, sd_u = moments(S1[:n // BLOC].sum(0), S2[:n // BLOC].sum(0), n, ref["centre"])
            dT = met.moyenne_ecart_type(T[:n])[0] - ref["E_T"]
            err["E[T*]"][r, i] = abs(T_eq[:n].mean() - ref["E_Teq"]) / s_Teq
            err["sigma[T*]"][r, i] = abs(T_eq[:n].std(ddof=1) - s_Teq) / s_Teq
            err["E[T(t)] L2_t"][r, i] = met.norme_t(dT, t) / n_sT
            err["E[T(t)] Linf_t"][r, i] = np.abs(dT[1:] / ref["sd_T"][1:]).max()
            err["E[u] L2_xt"][r, i] = met.norme_xt(E_u - ref["E_u"], h, t) / n_su
            err["sigma[u] L2_xt"][r, i] = met.norme_xt(sd_u - ref["sd_u"], h, t) / n_su
            err["W1(T*)"][r, i] = met.wasserstein(T_eq[:n], T_eq_tri) / s_Teq
            err["W2(T*)"][r, i] = met.wasserstein(T_eq[:n], T_eq_tri, 2) / s_Teq
            err["KS(T*)"][r, i] = met.kolmogorov_smirnov(T_eq[:n], T_eq_tri)
    n = np.asarray(tailles, dtype=float)
    facteur = np.sqrt(1 / n + 1 / n_ref)                               # les deux échantillons sont indépendants
    prediction = {                                                     # RMS (moments) ou moyenne (W1, KS) attendus
        "E[T*]": facteur, "E[T(t)] L2_t": facteur, "E[u] L2_xt": facteur,
        "sigma[T*]": np.sqrt((ref["kurt_Teq"] - 1) / 4) * facteur,
        "W1(T*)": np.sqrt(2 / np.pi) * met.integrale_J(ref["T_eq"]) / s_Teq * facteur,
        "KS(T*)": met.ESPERANCE_KS * facteur,
    }
    return err, prediction


def resume(err, prediction, tailles):
    """Erreur moyenne sur les répétitions (RMS pour les moments), pente log-log (sans le plus petit n) et rapport à la
    prédiction asymptotique."""
    lignes = {}
    for k, e in err.items():
        mesure = np.sqrt((e**2).mean(0)) if not k.startswith(("W", "KS")) else e.mean(0)
        pente = np.polyfit(np.log(tailles[1:]), np.log(mesure[1:]), 1)[0]
        lignes[k] = (mesure, pente, mesure / prediction[k] if k in prediction else None)
    return lignes


def tracer(ref, ex, tailles, prediction, lignes, fichier, titre, n_ref, R):
    """Référence T(t) et valeurs exactes, loi de T*, convergence du Monte Carlo et prédictions asymptotiques (troisième
    panneau omis si lignes est None : référence sans étude de convergence)."""
    fig, ax = plt.subplots(1, 3 if lignes is not None else 2, figsize=(15 if lignes is not None else 10, 4.5))
    niveaux = (np.arange(L) + 0.5) / L
    q = lambda p: ref["Q_T"][np.searchsorted(niveaux, p)]
    ax[0].fill_between(t, q(0.05), q(0.95), color="b", alpha=0.15, label="quantiles 5–95 %")
    ax[0].fill_between(t, q(0.25), q(0.75), color="b", alpha=0.3, label="quantiles 25–75 %")
    ax[0].plot(t, ref["E_T"], "b", label=f"$E[T(t)]$, référence $n = 2^{{{int(np.log2(n_ref))}}}$")
    ax[0].plot(t[::5], ex[0][:-1][::5], "o", mfc="none", color="r", label="valeur exacte")
    ax[0].axhline(ref["E_Teq"], color="k", ls=":", lw=1, label="$E[T^*]$")
    ax[0].set(xlabel="$t$", ylabel="$T$", title="Température moyenne $T(t)$")
    ax[0].legend(fontsize=8)

    bornes = np.quantile(ref["T_eq"], [5e-4, 1 - 5e-4])                 # queues extrêmes hors cadre (0,1 %)
    c, b = np.histogram(ref["T_eq"], bins=120, range=bornes)
    ax[1].stairs(c / (len(ref["T_eq"]) * np.diff(b)), b, fill=True, color="b", alpha=0.5)
    for p, style in ((0.05, ":"), (0.5, "--"), (0.95, ":")):
        ax[1].axvline(np.quantile(ref["T_eq"], p), color="k", ls=style, lw=1)
    ax[1].set(xlabel="$T^*$ (cadre : quantiles 0,05 à 99,95 %)", ylabel="densité",
              title=f"Loi de l'équilibre $T^*$ (quantiles 5, 50, 95 %)")

    if lignes is None:
        fig.suptitle(titre)
        fig.tight_layout()
        fig.savefig(fichier, dpi=150)
        return
    n = np.asarray(tailles, dtype=float)
    for k, nom in (("E[T*]", "$|E_n - E|\\,/\\,\\sigma$ ($T^*$)"), ("sigma[T*]", "$|\\sigma_n - \\sigma|\\,/\\,\\sigma$ ($T^*$)"),
                   ("E[u] L2_xt", "$\\|E_n[u] - E[u]\\|\\,/\\,\\|\\sigma_u\\|$"),
                   ("W1(T*)", "$W_1/\\sigma$ ($T^*$)"), ("KS(T*)", "KS ($T^*$)")):
        l, = ax[2].loglog(n, lignes[k][0], "o-", ms=4, label=nom)
        ax[2].loglog(n, prediction[k], "--", color=l.get_color(), lw=1)
    ax[2].set(xlabel="nombre de tirages $n$", ylabel="erreur (RMS ou moyenne)",
              title=f"Convergence vers la référence ({R} répétitions ;\ntirets : prédictions asymptotiques)")
    ax[2].legend(fontsize=8)
    fig.suptitle(titre)
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


def traiter(nom, cas, args, i_cas):
    """Contrôle, référence, validation et convergence pour un cas ; écrit le .npz et la figure."""
    print(f"\n{cas.titre} (N = {args.N})")
    pb = cas.probleme(args.N)
    suffixe = suffixe_maillage(args.N)
    mod = ChaleurJAX(pb, t)
    controler(mod, pb, cas)

    n_ref, paquet = 2**args.n_ref, 2**args.paquet
    tailles = [2**k for k in range(6, args.n_max + 1, 2)]
    graines = np.random.SeedSequence([args.graine, i_cas]).spawn(1 + args.repetitions)
    P, i_lois = interpolation(pb.x, X_POINTS), np.array([np.abs(t - s).argmin() for s in T_LOIS])
    U_c, u_c = mod.trajectoires(np.ones((1, M)), paquet=1)            # centrage : matériau nominal nu = 1
    centre, centre_eq = U_c[0], u_c[0]

    # 2. Référence
    debut = time.perf_counter()
    nus = tirer([cas.loi] * M, n_ref, graines[0])
    f = chaine(mod, P, i_lois, min(paquet, n_ref), centre, centre_eq)
    T, T_eq, pts, S1, S2, S1e, S2e = echantillonner(f, nus, min(paquet, n_ref))
    duree = time.perf_counter() - debut
    E_u, sd_u = moments(S1.sum(0), S2.sum(0), n_ref, centre)
    E_ueq, sd_ueq = moments(S1e.sum(0), S2e.sum(0), n_ref, centre_eq)
    (E_T, sd_T), (E_Teq, sd_Teq) = met.moyenne_ecart_type(T), met.moyenne_ecart_type(T_eq)
    ref = dict(h=pb.h, centre=centre, T_eq=T_eq, E_T=E_T, sd_T=sd_T, E_Teq=float(E_Teq), sd_Teq=float(sd_Teq),
               E_u=E_u, sd_u=sd_u, E_ueq=E_ueq, sd_ueq=sd_ueq,
               kurt_T=stats.kurtosis(T, axis=0, fisher=False), kurt_Teq=stats.kurtosis(T_eq, fisher=False),
               Q_T=met.quantiles_moyens(T, L), Q_Teq=met.quantiles_moyens(T_eq, L), Q_pts=met.quantiles_moyens(pts, L))
    ic = 1.96 * ref["sd_Teq"] / np.sqrt(n_ref)
    print(f"  Référence : {n_ref} tirages en {duree:.0f} s ({duree / n_ref * 1e6:.0f} µs par matériau, {appareil()}) ; "
          f"E[T*] = {ref['E_Teq']:.6f} ± {ic:.1e}, sigma[T*] = {ref['sd_Teq']:.6f}")

    # 3. Validation de la référence
    E, sd = np.append(ref["E_T"], ref["E_Teq"]), np.append(ref["sd_T"], ref["sd_Teq"])
    ex = valider(mod, nom, E, sd, np.append(ref["kurt_T"], ref["kurt_Teq"]), n_ref)

    if args.sans_convergence:
        dossier.mkdir(exist_ok=True)
        np.savez(dossier / f"reference_{nom}{suffixe}.npz", t=t, x=pb.x, nu=nus, n_ref=n_ref, graine=args.graine, L=L,
                 x_points=X_POINTS, t_lois=t[i_lois], E_exact=ex[0], sd_exact=ex[1], z_E=ex[2], z_sd=ex[3],
                 duree=duree, appareil=appareil(), **{k: v for k, v in ref.items() if k not in ("h", "centre")})
        tracer(ref, ex, None, None, None, dossier / f"reference_{nom}{suffixe}.png", f"{cas.titre} (N = {args.N})",
               n_ref, 0)
        return

    # 4. Convergence
    debut = time.perf_counter()
    f = chaine(mod, P, i_lois, BLOC, centre, centre_eq)
    err, prediction = convergence(f, cas, graines[1:], tailles, min(paquet, tailles[-1]), ref)
    lignes = resume(err, prediction, tailles)
    print(f"  Convergence ({args.repetitions} répétitions × {tailles[-1]} tirages, {time.perf_counter() - debut:.0f} s), "
          f"n = {', '.join(f'2^{int(np.log2(n))}' for n in tailles)} :")
    for k, (mesure, pente, rapport) in lignes.items():
        txt = f"    {k:16s} pente {pente:+.2f} ; erreur {' '.join(f'{m:.1e}' for m in mesure)}"
        if rapport is not None:
            txt += f" ; mesure / prédiction {' '.join(f'{x:.2f}' for x in rapport)}"
        print(txt)
    if args.repetitions >= 10:                                         # contrôle grossier (facteur sqrt 2, etc.)
        for k, (_, pente, rapport) in lignes.items():
            assert -0.65 < pente < -0.35, (k, pente)
            assert rapport is None or np.all(np.abs(rapport[1:] - 1) < 3 / np.sqrt(args.repetitions)), (k, rapport)

    dossier.mkdir(exist_ok=True)
    np.savez(dossier / f"reference_{nom}{suffixe}.npz", t=t, x=pb.x, nu=nus, n_ref=n_ref, graine=args.graine, L=L,
             x_points=X_POINTS, t_lois=t[i_lois], E_exact=ex[0], sd_exact=ex[1], z_E=ex[2], z_sd=ex[3],
             tailles=tailles, noms_erreurs=list(err), erreurs=np.array(list(err.values())),
             predictions=np.array([prediction.get(k, np.full(len(tailles), np.nan)) for k in err]),
             duree=duree, appareil=appareil(), **{k: v for k, v in ref.items() if k not in ("h", "centre")})
    tracer(ref, ex, tailles, prediction, lignes, dossier / f"reference_{nom}{suffixe}.png",
           cas.titre if args.N == N else f"{cas.titre} (N = {args.N})", n_ref, args.repetitions)


def redessiner(nom, cas, n=N):
    """Refait la figure depuis resultats/reference_{nom}[_N<n>].npz, sans recalcul."""
    suffixe = suffixe_maillage(n)
    d = np.load(dossier / f"reference_{nom}{suffixe}.npz")
    ref = {k: d[k] for k in ("T_eq", "E_T", "Q_T")} | {"E_Teq": float(d["E_Teq"])}
    ex = (d["E_exact"], d["sd_exact"], d["z_E"], d["z_sd"])
    titre = cas.titre if n == N else f"{cas.titre} (N = {n})"
    if "tailles" not in d.files:                                       # référence sans étude de convergence
        tracer(ref, ex, None, None, None, dossier / f"reference_{nom}{suffixe}.png", titre, int(d["n_ref"]), 0)
    else:
        tailles = d["tailles"]
        err = dict(zip(d["noms_erreurs"].tolist(), d["erreurs"]))
        prediction = {k: p for k, p in zip(d["noms_erreurs"].tolist(), d["predictions"]) if not np.isnan(p).all()}
        tracer(ref, ex, tailles, prediction, resume(err, prediction, tailles), dossier / f"reference_{nom}{suffixe}.png",
               titre, int(d["n_ref"]), d["erreurs"].shape[1])
    print(f"  {dossier / f'reference_{nom}{suffixe}.png'} redessinée")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Monte Carlo de référence (JAX) et convergence du Monte Carlo.")
    p.add_argument("--cas", choices=[*CAS, "les_deux"], default="les_deux")
    p.add_argument("--n-ref", type=int, default=20, help="log2 du nombre de tirages de la référence (défaut 20)")
    p.add_argument("--n-max", type=int, default=16, help="log2 de la plus grande taille étudiée (défaut 16)")
    p.add_argument("-R", "--repetitions", type=int, default=20, help="répétitions indépendantes (défaut 20)")
    p.add_argument("--paquet", type=int, default=None, help="log2 des paquets (défaut : 12 sur CPU, 14 sur GPU)")
    p.add_argument("--graine", type=int, default=20261209)
    p.add_argument("--N", type=int, default=N, help=f"noeuds intérieurs (défaut {N}) ; N + 1 multiple de {M} conseillé")
    p.add_argument("--sans-convergence", action="store_true",
                   help="référence seule, sans l'étude de convergence du Monte Carlo (indépendante du maillage)")
    p.add_argument("--figure", action="store_true", help="refait seulement les figures depuis les .npz existants")
    args = p.parse_args()
    if args.figure:
        for nom, cas in CAS.items():
            if args.cas in (nom, "les_deux"):
                redessiner(nom, cas, args.N)
        raise SystemExit
    if avertir_maillage(args.N):
        print(avertir_maillage(args.N))
    if args.paquet is None:
        args.paquet = 14 if jax.default_backend() == "gpu" else 12
    assert args.paquet >= 6 and (args.sans_convergence or 6 <= args.n_max < args.n_ref)
    print(f"JAX {jax.__version__}, {appareil()}, float64")
    for i, (nom, cas) in enumerate(CAS.items()):
        if args.cas in (nom, "les_deux"):
            traiter(nom, cas, args, i)
    plt.show()
