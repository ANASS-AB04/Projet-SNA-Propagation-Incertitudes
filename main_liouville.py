"""Liouville réduite (cas conductivité aléatoire).
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from chaleur.cas import CAS, M, temperature_moyenne
from reduction.lineaire import POD, SousEspaceActif, GalerkinLineaire

# effectue la reduction pour obtenir z = (z1, z2), eta = (eta1, eta2) et f(z,eta)
RESULTATS = Path(__file__).resolve().parent / "resultats"
nom = "conductivite"
cas = CAS[nom]
pb = cas.probleme()
mc = np.load(RESULTATS / f"monte_carlo_{nom}.npz")
t, nus, U = mc["t"], mc["nu"], mc["u"]           
pod = POD(U[:400], 2)                                                                           # u -> z = (z1, z2)
materiau = SousEspaceActif(pb, nus[:400], M, cas.phi, cas.phi_inv).avec_dimension(2)            # nu -> eta = (eta1, eta1)
rom = GalerkinLineaire(pb, pod, materiau)                                                       # f(z, eta)


# Definition de la probabilite de eta
sigma = 0.3                                 # celui pose pour def la variance de k_m
m = -materiau.W.T @ materiau.phibar             # Car E[log(km)]=0 et eta = W^T(logk - phibar)
def densite_eta(eta1, eta2):            # Densité gausienne (prod de 2 gaussiennes N(meta, sigmaeta))
    return np.exp(-((eta1 - m[0])**2 + (eta2 - m[1])**2) / (2 * sigma**2)) / (2 * np.pi * sigma**2)


# ----Creation de la grille en 4D
# Grille sur (eta1, eta2)
m1, m2 = 8, 8
bords_eta1 = np.linspace(m[0] - 4 * sigma, m[0] + 4 * sigma, m1 + 1)            # repartition sur eta1
bords_eta2 = np.linspace(m[1] - 4 * sigma, m[1] + 4 * sigma, m2 + 1)            # repartition sur eta2
eta1 = (bords_eta1[1:] + bords_eta1[:-1]) / 2           # centres des cases en eta1
eta2 = (bords_eta2[1:] + bords_eta2[:-1]) / 2           # centres des cases en eta2
deta1 = bords_eta1[1] - bords_eta1[0]                   # pas sur eta1
deta2 = bords_eta2[1] - bords_eta2[0]                   # pas sur eta2


# Grille sur (z1, z2)
chemins = np.zeros((m1, m2, len(t), 2))
for k in range(m1):         # trajectoires de sur (z1, z2) pour chaques temps t
    for l in range(m2):
        chemins[k, l] = rom.trajectoire([eta1[k], eta2[l]], t)

ecart_type = chemins.reshape(-1, len(t), 2).std(axis=0).max(axis=0)
bas = chemins.min(axis=(0, 1, 2)) - 1.5 * ecart_type            # le min de toutes les trajectoires
haut = chemins.max(axis=(0, 1, 2)) + 1.5 * ecart_type           # le max de toutes les trajectoires
n1, n2 = 100, 40
bords1 = np.linspace(bas[0], haut[0], n1 + 1)           # repartition sur z1
bords2 = np.linspace(bas[1], haut[1], n2 + 1)           # repartition sur z2
z1 = (bords1[1:] + bords1[:-1]) / 2                     # centres des cases en z1
z2 = (bords2[1:] + bords2[:-1]) / 2                     # centres des cases en z2
dz1 = bords1[1] - bords1[0]                             # pas sur z1
dz2 = bords2[1] - bords2[0]                             # pas sur z2


dV = dz1 * dz2 * deta1 * deta2                          # volume d'une case 4D

# --- Initialisation de P
# def de la densite de eta au centre des cases sur (eta1, eta2)
p_eta = np.zeros((m1, m2))          
for k in range(m1):
    for l in range(m2):
        p_eta[k, l] = densite_eta(eta1[k], eta2[l])

z0 = rom.z0             
p0 = np.zeros((n1, n2))
# initialisation de p0_(z)
for i in range(n1):
    for j in range(n2):
        p0[i, j] = np.exp(-0.5 * ((z1[i] - z0[0]) / (2 * dz1))**2 - 0.5 * ((z2[j] - z0[1]) / (2 * dz2))**2)

# remplissage de la densité de proba P(z1, z2, eta1, eta2)
P = np.zeros((n1, n2, m1, m2))
for k in range(m1):
    for l in range(m2):
        P[:, :, k, l] = p0 * p_eta[k, l]
P = P / (P.sum() * dV)                                  # renormalisation


# creation de a pour upwind
# ===
# a1[i,j,j,l] = A11*z1[i+1] + A12*z2[j]   + c1
# a2[i,j,k,l] = A21*z1[i]   + A22*z2[j+1] + c2
# pour eta a = 0 car derive null
# ===
a1 = np.zeros((n1 - 1, n2, m1, m2))
a2 = np.zeros((n1, n2 - 1, m1, m2))
for k in range(m1):
    for l in range(m2):
        A, c = rom.operateur([eta1[k], eta2[l]])        # f(z, eta_kl) = A z + c, calculé une fois par case eta
        for i in range(n1 - 1):
            for j in range(n2):
                a1[i, j, k, l] = A[0, 0] * bords1[i + 1] + A[0, 1] * z2[j] + c[0]
        for i in range(n1):
            for j in range(n2 - 1):
                a2[i, j, k, l] = A[1, 0] * z1[i] + A[1, 1] * bords2[j + 1] + c[1]


# pas de temps
dt = 0.9 / (np.abs(a1).max() / dz1 + np.abs(a2).max() / dz2)

T = np.zeros((n1, n2))
for i in range(n1):
    for j in range(n2):
        T[i, j] = temperature_moyenne(pod.decoder(np.array([z1[i], z2[j]])))

# --- schema upwind 
E_T = np.zeros(len(t)) 
E_T[0] = np.sum(T[:, :, None, None] * P) * dV
bord_max = 0.0

s = 0.0
for n in range(1, len(t)):          # Boucle pour enregistrer aux diff tps
    print("temps =", t[n])
    while s < t[n] - 1e-14:
        h = min(dt, t[n] - s)           #Pour tomber pile au dernier coup
        # Flux upwind
        # ===
        # F1[i+1/2,j,k,l] = | a1 * P[i,j,k,l]   si a1 > 0
        #                   | a1 * P[i+1,j,k,l] si a1 < 0
        # 
        # F2[i,j+1/2,k,l] = | a2 * P[i,j,k,l]   si a2 > 0
        #                   | a2 * P[i,j+1,k,l] si a2 < 0
        # ===
        F1 = a1 * np.where(a1 > 0, P[:-1, :, :, :], P[1:, :, :, :])
        F2 = a2 * np.where(a2 > 0, P[:, :-1, :, :], P[:, 1:, :, :])
        # Chaque cellule perd ce qui sort par ses faces et gagne ce qui entre
        # ===
        # Pn+1 = pn - h/dz1(F1[i+1/2]-F1[i-1/2]) - h/dz2(F2[j+1/2]-F2[j-1/2])
        # ===
        P[:-1, :, :, :] -= h * F1 / dz1
        P[1:, :, :, :] += h * F1 / dz1
        P[:, :-1, :, :] -= h * F2 / dz2
        P[:, 1:, :, :] += h * F2 / dz2
        P[P < 1e-200] = 0.0          # efface des nombres minuscules qui ralentiraient le calcul
        s += h
    # E[T(t[n])] = sum_ijkl Tij * P(t[n])[i,j,k,l] * dV
    E_T[n] = np.sum(T[:, :, None, None] * P) * dV
    # pour verif que la grille est assez grande regarder le bord
    masse_z = P.sum(axis=(2, 3)) * dV                    # masse de chaque case z, shape (n1, n2)
    masse_bord = masse_z.sum() - masse_z[2:-2, 2:-2].sum()
    bord_max = max(bord_max, masse_bord)

print(f"Probabilité max dans les cases du bord : {bord_max:.1e} (doit rester à 0)")

# integration sur les eta (apres car pas dans les derives)
p_z = np.zeros((n1, n2))                                # loi de z à t final
for k in range(m1):
    for l in range(m2):
        p_z += P[:, :, k, l] * deta1 * deta2

# Vérifications
print(f"Masse totale à la fin : {P.sum() * dV:.12f} (doit valoir 1)")

w = p_eta / p_eta.sum()                                 # poids de chaque case eta
T_exact = np.zeros(len(t))                              # même calcul avec les trajectoires exactes
for k in range(m1):
    for l in range(m2):
        T_exact += w[k, l] * temperature_moyenne(pod.decoder(chemins[k, l]))
print(f"Erreur de grille (Liouville contre trajectoires exactes) : {np.abs(E_T - T_exact).max():.1e}")

T_mc = temperature_moyenne(U).mean(axis=0)              # Monte Carlo du modèle complet, 500 matériaux
print(f"Écart à E[T] du Monte Carlo (500 matériaux) : {np.abs(E_T - T_mc).max():.1e}")

# Figures
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
ax[0].pcolormesh(bords1, bords2, p_z.T, cmap="magma_r", shading="flat")
for k in range(m1):
    for l in range(m2):
        if w[k, l] > 1e-3:
            ax[0].plot(chemins[k, l, :, 0], chemins[k, l, :, 1], color="tab:blue", lw=0.5)
ax[0].set(xlabel="$z_1$", ylabel="$z_2$", title=f"Loi de z à $t = {t[-1]:g}$ (en bleu : chemins exacts)")
ax[1].plot(t, T_mc, "k", label="Monte Carlo, modèle complet (500 matériaux)")
ax[1].plot(t, E_T, "r--", label="Liouville 4D")
ax[1].set(xlabel="$t$", ylabel="$E[T(t)]$", title="Température moyenne")
ax[1].legend()
fig.tight_layout()
fig.savefig(RESULTATS / f"liouville_{nom}.png", dpi=150)
plt.show()


