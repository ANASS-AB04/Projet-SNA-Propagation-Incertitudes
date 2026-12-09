"""Liouville réduite (cas conductivité aléatoire).
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from chaleur.cas import CAS, M, temperature_moyenne
from reduction.lineaire import POD, SousEspaceActif, GalerkinLineaire

for nom in ["conductivite", "source"] :
    # 1. Construction du modèle réduit 
    cas = CAS[nom]
    pb = cas.probleme()
    mc = np.load(Path(__file__).resolve().parent / "resultats" / f"monte_carlo_{nom}.npz")
    t, nus, U = mc["t"], mc["nu"], mc["u"]                                                           # instants, 500 matériaux, 500 trajectoires complètes
    pod = POD(U[:400], 2)                                                                           # u -> z = (z1, z2)
    materiau = SousEspaceActif(pb, nus[:400], M, cas.phi, cas.phi_inv).avec_dimension(2)            # nu -> eta
    rom = GalerkinLineaire(pb, pod, materiau)                                                       # f(z, eta)
    # 2. 20 matériaux de la base de test
    etas = materiau.encoder(nus[400:420])
    Q = len(etas)

    # 3. Gener la grille dans le plan (z1, z2) 
    chemins = np.array([rom.trajectoire(eta, t) for eta in etas])               # traj sur les 20 eta de test pris avant
    T_chemins = temperature_moyenne(pod.decoder(chemins)).mean(axis=0)
    bas, haut = chemins.min(axis=(0, 1)), chemins.max(axis=(0, 1))              
    bas, haut = bas - 0.15 * (haut - bas), haut + 0.15 * (haut - bas) 
    grilles = [(50, 20), (100, 40), (200, 80)]
    # grilles = [ (100, 40) ]
    liste_dz, liste_err = [], []
    for n1, n2 in grilles:
    # n1, n2 = 100, 40                                                       
        bords1, bords2 = np.linspace(bas[0], haut[0], n1 + 1), np.linspace(bas[1], haut[1], n2 + 1) 
        c1, c2 = (bords1[1:] + bords1[:-1]) / 2, (bords2[1:] + bords2[:-1]) / 2  
        dz1, dz2 = bords1[1] - bords1[0], bords2[1] - bords2[0]                    # La largeur d'une case


        faces1 = np.stack(np.meshgrid(bords1, c2, indexing="ij"), axis=-1)
        faces2 = np.stack(np.meshgrid(c1, bords2, indexing="ij"), axis=-1)
        a1 = np.array([rom.vitesse(faces1, eta)[..., 0] for eta in etas])[:, 1:-1]   
        a2 = np.array([rom.vitesse(faces2, eta)[..., 1] for eta in etas])[:, :, 1:-1]  

        # Pas de temps en un pas il ne doit pas traverser plus d'une cellule
        dt = 0.9 / (np.abs(a1).max() / dz1 + np.abs(a2).max() / dz2)       


        Z1, Z2 = np.meshgrid(c1, c2, indexing="ij")
        z0 = rom.z0
        p0 = np.exp(-0.5 * (((Z1 - z0[0]) / (2 * dz1))**2 + ((Z2 - z0[1]) / (2 * dz2))**2)) # gaussienne centré en Z01, Z02
        p0 /= p0.sum() * dz1 * dz2
        P = np.array([p0] * Q)                                     # un nuage par matériau : tableau (Q, n1, n2)

        # Température moyenne T
        T_cellule = temperature_moyenne(pod.decoder(np.stack([Z1, Z2], axis=-1)))

        # 4. On avance et on calcule E[T(t)] 
        E_T = np.empty(len(t))
        E_T[0] = (P * T_cellule).sum(axis=(1, 2)).mean() * dz1 * dz2
        s = 0.0
        for k in range(1, len(t)):
            while s < t[k]:
                h = min(dt, t[k] - s)                   #Pour tomber pile au dernier coup
                # Flux upwind sur chaque face 
                F1 = a1 * np.where(a1 > 0, P[:, :-1, :], P[:, 1:, :])
                F2 = a2 * np.where(a2 > 0, P[:, :, :-1], P[:, :, 1:])
                # Chaque cellule perd ce qui sort par ses faces et gagne ce qui entre
                P[:, :-1, :] -= h * F1 / dz1
                P[:, 1:, :] += h * F1 / dz1
                P[:, :, :-1] -= h * F2 / dz2
                P[:, :, 1:] += h * F2 / dz2
                P[P < 1e-200] = 0.0          # efface des nombres minuscules qui ralentiraient le calcul
                s += h
            E_T[k] = (P * T_cellule).sum(axis=(1, 2)).mean() * dz1 * dz2

        err = np.abs(E_T - T_chemins).max()
        liste_dz.append(dz1)
        liste_err.append(err)
        print(f"Avec une grille {n1}x{n2} : erreur de grille = {err:.1e}")
        
        
    print("Ordre :", np.log(liste_err[-2] / liste_err[-1]) / np.log(liste_dz[-2] / liste_dz[-1]))

    # Résultats 
    plt.figure()
    plt.loglog(liste_dz, liste_err, "o-", label="erreur de grille")
    plt.loglog(liste_dz, liste_err[-1] * np.array(liste_dz) / liste_dz[-1], "k--", label="pente 1")
    plt.xlabel("$dz_1$ (taille d'une case)"); plt.ylabel("erreur max sur E[T]")
    plt.title(f"Convergence de l'upwind ({nom})"); plt.legend()
    plt.savefig(Path(__file__).resolve().parent / "resultats" / f"convergence_liouville_{nom}.png", dpi=150)

    T_mc = temperature_moyenne(U).mean(axis=0)                 # Monte Carlo du modèle complet, 500 matériaux
    print(f"Masse de chaque nuage à la fin : entre {P.sum(axis=(1, 2)).min() * dz1 * dz2:.12f} "
        f"et {P.sum(axis=(1, 2)).max() * dz1 * dz2:.12f} (conseratif donc doit être = 1)")
    print(f"Plus grand écart sur E[T(t)] entre Liouville (20 matériaux) et Monte Carlo (500) : {np.abs(E_T - T_mc).max():.1e}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].pcolormesh(bords1, bords2, P.mean(axis=0).T, cmap="magma_r", shading="flat")
    for chemin in chemins:
        ax[0].plot(chemin[:, 0], chemin[:, 1], color="tab:blue", lw=0.5)
    ax[0].set(xlabel="$z_1$", ylabel="$z_2$", title=f"Nuages à $t = {t[-1]:g}$ (en bleu : chemins exacts)")
    ax[1].plot(t, T_mc, "k", label="Monte Carlo, modèle complet (500 matériaux)")
    ax[1].plot(t, E_T, "r--", label="Liouville réduite (20 matériaux)")
    ax[1].set(xlabel="$t$", ylabel="$E[T(t)]$", title="Température moyenne")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(Path(__file__).resolve().parent / "resultats" / f"liouville_{nom}.png", dpi=150)
    plt.show()
