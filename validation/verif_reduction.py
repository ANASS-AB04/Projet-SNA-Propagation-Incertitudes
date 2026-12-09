"""Vérification du modèle réduit linéaire dans la boucle de propagation d'incertitude (conductivité OU source aléatoire).

valid_reduction_lineaire.py vérifie les propriétés exactes de la POD, du sous-espace actif et de Galerkin. Ici, on
mesure ce que le réduit change aux statistiques de l'observable de production T = h sum_i u_i (trapèzes) :
    1. décomposition hors ligne / en ligne : Ahat(nu~) et chat(nu~) sont affines en nu~ = D_nu(eta), ce qui rend le
       Monte Carlo du réduit quasi gratuit (Benner et al., 2015) ;
    2. Monte Carlo réduit contre Monte Carlo complet : l'erreur du réduit plafonne à son biais, calculé exactement
       (affinité ou Gauss-Hermite appliquées au réduit), d'où le nombre de tirages au-delà duquel il ne suffit plus
       (Peherstorfer et al., 2018) ;
    3. taille de l'apprentissage : 400 matériaux sont-ils nécessaires ? ;
    4. erreur selon t : projection de l'état, fermeture, réduction du matériau.

Prérequis : python3 main.py (resultats/monte_carlo_*.npz). Durée : environ 30 s.
"""
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import subspace_angles

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))                                    # rend les paquets importables
from chaleur.cas import CAS, M, temperature_moyenne
from chaleur.solveurs import transitoire, stationnaire
from chaleur.monte_carlo import tirer
from reduction.lineaire import POD, SousEspaceActif, GalerkinLineaire
from validation.references import reference

RESULTATS = RACINE / "resultats"
NOMS = {"conductivite": "Conductivité aléatoire", "source": "Source aléatoire"}
COULEURS = {"conductivite": "C0", "source": "C1"}
STYLE_ROM = {(2, 2): ("C3", "o"), (3, 3): ("C2", "s")}             # couleur : modèle réduit (d_u, d_nu)
COULEUR_23 = "C4"                                                  # réduit d_u = 2, d_nu = 3 (erreur selon t)
N_APP = 400                                                        # apprentissage de main_reduction.py ; test : les 100 suivants
TAILLES = [5, 10, 25, 50, 100, 200, 400]
R, N_MAX = 100, 10**5                                              # Monte Carlo du réduit
NS = np.unique(np.logspace(1, 5, 21).astype(int))


class ReduitAffine:
    """Décomposition hors ligne / en ligne de GalerkinLineaire : A(nu) et b(nu) sont affines en nu (k ou s), donc

        Ahat(nu~) = Ahat_0 + sum_m nu~_m Ahat_m,   chat(nu~) = chat_0 + sum_m nu~_m chat_m,   nu~ = D_nu(E_nu(nu)),

    avec Ahat_m = V^T (A(e_m) - A(0)) V, etc. En ligne, l'équilibre ne coûte qu'un système d_u x d_u.
    """

    def __init__(self, rom):
        pb, V, ub = rom.pb, rom.pod.V, rom.pod.ubar
        A0, b0 = pb.operateur(np.zeros(M))
        self.A0, self.c0 = V.T @ (A0 @ V), V.T @ (A0 @ ub + b0)
        Am, cm = [], []
        for m in range(M):
            A, b = pb.operateur(np.eye(M)[m])
            Am.append(V.T @ ((A - A0) @ V))
            cm.append(V.T @ ((A - A0) @ ub + b - b0))
        self.Am, self.cm, self.rom = np.array(Am), np.array(cm), rom
        self.T0, self.dT = temperature_moyenne(ub), temperature_moyenne(V.T)   # T(D_u(z)) = T0 + z . dT (T linéaire)

    def operateurs(self, nus):
        nt = self.rom.materiau.decoder(self.rom.materiau.encoder(np.atleast_2d(nus)))
        return self.A0 + np.einsum("nm,mij->nij", nt, self.Am), self.c0 + nt @ self.cm

    def T_equilibre(self, nus):
        A, c = self.operateurs(nus)
        return self.T0 + np.linalg.solve(A, -c[..., None])[..., 0] @ self.dT


def charger(nom):
    mc = np.load(RESULTATS / f"monte_carlo_{nom}.npz")
    return mc["t"], mc["nu"], mc["u"]


def apprendre(nom, pb, nus, U, n, d_u_max=3):
    cas = CAS[nom]
    return POD(U[:n], d_u_max), SousEspaceActif(pb, nus[:n], M, cas.phi, cas.phi_inv)


def erreur_relative(u, v):
    """|u - v|_2 / |u|_2 par matériau et par instant (dernier axe : espace)."""
    return np.linalg.norm(u - v, axis=-1) / np.linalg.norm(u, axis=-1)


# ----------------------------------------------------------------------------------------------------------------------
def calculer_uq(nom, pb, pod, sa, graine):
    """Biais exact du réduit sur E[T*], Monte Carlo du réduit sur R répétitions, coûts par tirage."""
    cas = CAS[nom]
    E_fom, s_fom = reference(nom, lambda nu: temperature_moyenne(stationnaire(pb, nu)))
    d = {"E_fom": E_fom, "s_fom": s_fom, "NS": NS}
    nus_ctrl = tirer([cas.loi] * M, 20, graine)
    for du, dn in STYLE_ROM:
        rom = GalerkinLineaire(pb, pod.avec_dimension(du), sa.avec_dimension(dn))
        aff = ReduitAffine(rom)
        # Contrôle : décomposition affine = assemblage complet puis projection
        A, c = aff.operateurs(nus_ctrl)
        ecart = 0.0
        for i, nu in enumerate(nus_ctrl):
            Ah, ch = rom.operateur(rom.materiau.encoder(nu))
            ecart = max(ecart, np.max(np.abs(A[i] - Ah)) / np.max(np.abs(Ah)), np.max(np.abs(c[i] - ch)) / np.max(np.abs(ch)))
        T_rom_ctrl = aff.T_equilibre(nus_ctrl)
        T_rom_ref = np.array([temperature_moyenne(rom.pod.decoder(rom.equilibre(rom.materiau.encoder(nu)))) for nu in nus_ctrl])
        E_rom, s_rom = reference(nom, lambda nu: aff.T_equilibre(nu)[0])
        # Monte Carlo du réduit : erreur de l'estimateur de E[T*] par rapport à la vraie espérance (modèle complet)
        rng_graines = graine + 1 + np.arange(R)
        moy = np.array([np.cumsum(aff.T_equilibre(tirer([cas.loi] * M, N_MAX, int(g))))[NS - 1] / NS for g in rng_graines])
        cle = f"{du}{dn}"
        d.update({f"ecart_affine_{cle}": max(ecart, np.max(np.abs(T_rom_ctrl - T_rom_ref))),
                  f"E_rom_{cle}": E_rom, f"s_rom_{cle}": s_rom, f"biais_{cle}": E_rom - E_fom,
                  f"rmse_{cle}": np.sqrt(np.mean((moy - E_fom)**2, axis=0)),
                  f"n_croisement_{cle}": (1.96 * s_fom / abs(E_rom - E_fom))**2})
        # Coûts par tirage : réduit assemblé (GalerkinLineaire), réduit affine en lot
        debut = time.perf_counter()
        for nu in nus_ctrl:
            rom.equilibre(rom.materiau.encoder(nu))
        d[f"cout_rom_assemble_{cle}"] = (time.perf_counter() - debut) / len(nus_ctrl)
        lot = tirer([cas.loi] * M, 10**5, graine + 999)
        debut = time.perf_counter()
        aff.T_equilibre(lot)
        d[f"cout_rom_affine_{cle}"] = (time.perf_counter() - debut) / len(lot)
    debut = time.perf_counter()
    for nu in nus_ctrl:
        stationnaire(pb, nu)
    d["cout_fom_equilibre"] = (time.perf_counter() - debut) / len(nus_ctrl)
    t = np.linspace(0, 1, 51)
    debut = time.perf_counter()
    for nu in nus_ctrl[:5]:
        transitoire(pb, nu, t)
    d["cout_fom_transitoire"] = (time.perf_counter() - debut) / 5
    return d


def calculer_apprentissage(nom, pb, t, nus, U, sa_400):
    """Erreur sur les 100 matériaux de test selon le nombre de matériaux d'apprentissage."""
    test = slice(N_APP, None)
    d = {"tailles": np.array(TAILLES)}
    for cle in ("22", "33"):
        d[f"moy_{cle}"], d[f"max_{cle}"], d[f"biais_{cle}"] = [], [], []
    d["angle"] = []
    E_fom = reference(nom, lambda nu: temperature_moyenne(stationnaire(pb, nu)))[0]
    for n in TAILLES:
        pod, sa = apprendre(nom, pb, nus, U, n)
        for du, dn in STYLE_ROM:
            rom = GalerkinLineaire(pb, pod.avec_dimension(du), sa.avec_dimension(dn))
            U_rom = np.array([rom.pod.decoder(rom.trajectoire(rom.materiau.encoder(nu), t)) for nu in nus[test]])
            e = erreur_relative(U[test], U_rom)
            cle = f"{du}{dn}"
            d[f"moy_{cle}"].append(e.mean())
            d[f"max_{cle}"].append(e.max())
            aff = ReduitAffine(rom)
            d[f"biais_{cle}"].append(reference(nom, lambda nu: aff.T_equilibre(nu)[0])[0] - E_fom)
        d["angle"].append(np.degrees(subspace_angles(sa.directions[:, :2], sa_400.directions[:, :2]).max()))
    return {k: np.array(v) for k, v in d.items()}


def calculer_temps(pb, t, nus, U, pod, sa):
    """Erreur relative selon t sur le test, d_u = 2 : projection, réduit d_nu = 3 (fermeture), réduit d_nu = 2."""
    test = slice(N_APP, None)
    p2 = pod.avec_dimension(2)
    d = {"t": t}
    courbes = {"proj": p2.decoder(p2.encoder(U[test]))}
    for dn in (3, 2):
        rom = GalerkinLineaire(pb, p2, sa.avec_dimension(dn))
        courbes[f"rom2{dn}"] = np.array([rom.pod.decoder(rom.trajectoire(rom.materiau.encoder(nu), t)) for nu in nus[test]])
    for k, V in courbes.items():
        e = erreur_relative(U[test], V)
        d[f"moy_{k}"], d[f"max_{k}"] = e.mean(axis=0), e.max(axis=0)
    return d


# ----------------------------------------------------------------------------------------------------------------------
def grille(ax):
    ax.grid(True, which="major", lw=0.3, color="0.85")


def tracer_uq(ax, d, nom):
    ns, s = d["NS"], float(d["s_fom"])
    ax.loglog(ns, s / np.sqrt(ns), "k-", lw=1, label="complet : $\\sigma/\\sqrt{n}$ (vérifié)")
    for (du, dn), (c, mk) in STYLE_ROM.items():
        cle = f"{du}{dn}"
        b = abs(float(d[f"biais_{cle}"]))
        ax.loglog(ns, d[f"rmse_{cle}"], mk, ms=4, color=c, label=f"réduit $d_u = {du}$, $d_\\nu = {dn}$ : RMSE mesurée")
        ax.loglog(ns, np.sqrt(b**2 + float(d[f"s_rom_{cle}"])**2 / ns), "-", lw=0.8, color=c)
        ax.axhline(b, color=c, lw=0.8, ls=":")
        ax.text(ns[0], b * 1.15, f"biais {b:.1e}", color=c, fontsize=7.5, va="bottom")
    ax.set(xlabel="nombre de tirages $n$", ylabel="RMSE de l'estimateur de $E[T^*]$",
           title=f"{NOMS[nom]} : Monte Carlo du réduit ($R = {R}$)")
    grille(ax)


def tracer_apprentissage(ax, d, nom):
    for (du, dn), (c, mk) in STYLE_ROM.items():
        cle = f"{du}{dn}"
        ax.loglog(d["tailles"], d[f"moy_{cle}"], mk + "-", ms=4, color=c, label=f"$d_u = {du}$, $d_\\nu = {dn}$ : moyenne")
        ax.loglog(d["tailles"], d[f"max_{cle}"], mk + "--", ms=4, mfc="none", color=c, label=f"$d_u = {du}$, $d_\\nu = {dn}$ : max")
    ax.set(xlabel="matériaux d'apprentissage", ylabel="erreur relative sur le test",
           title=f"{NOMS[nom]} : taille de l'apprentissage")
    grille(ax)


def tracer_temps(ax, d, nom):
    """Projection en trait large dessous : quand les courbes se confondent, l'erreur n'est que de la projection."""
    styles = {"proj": ("0.6", 3.5, "projection $d_u = 2$ (meilleure possible)"),
              "rom23": (COULEUR_23, 1.4, "réduit $d_u = 2$, $d_\\nu = 3$"),
              "rom22": (STYLE_ROM[(2, 2)][0], 1.4, "réduit $d_u = 2$, $d_\\nu = 2$")}
    for k, (c, lw, lab) in styles.items():
        ax.semilogy(d["t"], d[f"moy_{k}"], "-", lw=lw, color=c, label=f"{lab} : moyenne")
        ax.semilogy(d["t"], d[f"max_{k}"], "--", lw=0.8 if k != "proj" else 2, color=c, label="max" if k == "rom22" else None)
    ax.set(xlabel="$t$", ylabel="erreur relative (100 matériaux de test)", title=f"{NOMS[nom]} : erreur selon $t$")
    grille(ax)


def aplatir(dico):
    return {f"{nom}_{k}": v for nom, d in dico.items() for k, v in d.items()}


if __name__ == "__main__":
    uq, app, tps = {}, {}, {}
    for k, (nom, cas) in enumerate(CAS.items()):
        print(f"\n{cas.titre}")
        pb = cas.probleme()
        t, nus, U = charger(nom)
        pod, sa = apprendre(nom, pb, nus, U, N_APP)
        debut = time.perf_counter()
        uq[nom] = calculer_uq(nom, pb, pod, sa, graine=3000 + 1000 * k)
        app[nom] = calculer_apprentissage(nom, pb, t, nus, U, sa)
        tps[nom] = calculer_temps(pb, t, nus, U, pod, sa)
        d, a, e = uq[nom], app[nom], tps[nom]
        print(f"  ({time.perf_counter() - debut:.0f} s) E[T*] complet (référence) = {d['E_fom']:.6f}, écart-type = {d['s_fom']:.6f}")
        for cle in ("22", "33"):
            b = d[f"biais_{cle}"]
            print(f"  Réduit d_u = {cle[0]}, d_nu = {cle[1]} : décomposition affine / assemblage = {d[f'ecart_affine_{cle}']:.1e} ; "
                  f"E[T*] = {d[f'E_rom_{cle}']:.6f}, biais = {b:+.1e} ({100 * b / d['E_fom']:+.2f} %), "
                  f"écart-type = {d[f's_rom_{cle}']:.6f} ; biais = IC à 95 % du complet pour n = {d[f'n_croisement_{cle}']:.0f}")
            rmse_th = np.sqrt(b**2 + d[f"s_rom_{cle}"]**2 / NS[-1])
            print(f"      RMSE du Monte Carlo réduit à n = {NS[-1]} : mesurée {d[f'rmse_{cle}'][-1]:.2e}, attendue {rmse_th:.2e}")
            assert d[f"ecart_affine_{cle}"] < 1e-12, "décomposition affine différente de l'assemblage complet"
            assert abs(d[f"rmse_{cle}"][-1] / rmse_th - 1) < 0.3, "le Monte Carlo du réduit ne plafonne pas à son biais"
        print(f"  Coût par tirage : complet équilibre {1e3 * d['cout_fom_equilibre']:.3f} ms, transitoire "
              f"{1e3 * d['cout_fom_transitoire']:.1f} ms | réduit 2/2 assemblé {1e3 * d['cout_rom_assemble_22']:.3f} ms, "
              f"affine en lot {1e6 * d['cout_rom_affine_22']:.2f} µs")
        print("  Apprentissage, erreur moyenne / max (2/2) : " + ", ".join(
            f"{n} : {m:.1e} / {x:.1e}" for n, m, x in zip(a["tailles"], a["moy_22"], a["max_22"])))
        print("  Apprentissage, erreur moyenne (3/3) : " + ", ".join(f"{n} : {m:.1e}" for n, m in zip(a["tailles"], a["moy_33"])))
        print("  Angle principal max entre W(n) et W(400), d_nu = 2 (degrés) : " + ", ".join(
            f"{n} : {x:.1f}" for n, x in zip(a["tailles"], a["angle"])))
        print("  Biais sur E[T*] (2/2) : " + ", ".join(f"{n} : {b:+.1e}" for n, b in zip(a["tailles"], a["biais_22"])))
        i0, ieq = 0, -1
        print(f"  Erreur selon t (moyenne) : t = 0 : projection {e['moy_proj'][i0]:.1e} ; max sur t : projection "
              f"{e['moy_proj'].max():.1e}, 2/3 {e['moy_rom23'].max():.1e}, 2/2 {e['moy_rom22'].max():.1e} ; t = 1 : "
              f"2/2 {e['moy_rom22'][ieq]:.1e} (max {e['max_rom22'][ieq]:.1e})")
        assert a["moy_22"][-1] <= 1.1 * a["moy_22"][TAILLES.index(100)], "l'erreur n'est pas stabilisée à 400 matériaux"

    np.savez(RESULTATS / "verif_reduction.npz", **aplatir({f"uq_{n}": d for n, d in uq.items()}),
             **aplatir({f"app_{n}": d for n, d in app.items()}), **aplatir({f"tps_{n}": d for n, d in tps.items()}))

    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))
    for i, nom in enumerate(CAS):
        tracer_uq(ax[i, 0], uq[nom], nom)
        tracer_apprentissage(ax[i, 1], app[nom], nom)
        tracer_temps(ax[i, 2], tps[nom], nom)
    for a in ax.flat:
        a.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(RESULTATS / "verif_reduction.png", dpi=150)
    print("\nVérification du réduit dans la boucle de propagation d'incertitude : OK")
    plt.show()
