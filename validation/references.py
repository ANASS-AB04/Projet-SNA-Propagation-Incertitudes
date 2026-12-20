"""Références indépendantes du Monte Carlo pour les deux cas de production (conductivité OU source aléatoire).

    - source : A est fixe, b linéaire en s et u0 fixé, donc u(t; s) est affine en s. Toute observable linéaire
      Y(s) = Y(0) + sum_m s_m g_m, avec g_m = Y(e_m) - Y(0) : E[Y] et Var[Y] sont exactes avec M + 1 résolutions ;
    - conductivité : log k_m ~ N(0, sigma^2) iid et Y holomorphe en log k (u* rationnelle en k, sans pôle pour k > 0) :
      quadrature de Gauss-Hermite tensorisée, à convergence spectrale (Xiu, 2010).
"""
import itertools

import numpy as np

from chaleur.cas import CAS, M


def affine(resoudre, loi):
    """Moyenne et écart-type exacts de Y(s) = resoudre(s), affine en s, s_m iid de loi `loi`.

    Renvoie aussi Y(0) et les g_m (tableau (M, ...)), pour évaluer Y en n'importe quel s sans résoudre.
    """
    Y0 = np.asarray(resoudre(np.zeros(M)), dtype=float)
    g = np.array([np.asarray(resoudre(np.eye(M)[m]), dtype=float) - Y0 for m in range(M)])
    return Y0 + loi.mean() * g.sum(axis=0), loi.std() * np.sqrt((g**2).sum(axis=0)), Y0, g


def gauss_hermite(resoudre, q, sigma):
    """Moyenne et écart-type de Y(k) = resoudre(k), log k_m ~ N(0, sigma^2) iid : q^M noeuds tensorisés."""
    x, w = np.polynomial.hermite_e.hermegauss(q)                   # poids de la gaussienne réduite
    w = w / w.sum()
    E = E2 = 0.0
    for idx in itertools.product(range(q), repeat=M):
        Y = np.asarray(resoudre(np.exp(sigma * x[list(idx)])), dtype=float)
        p = np.prod(w[list(idx)])
        E, E2 = E + p * Y, E2 + p * Y**2
    return E, np.sqrt(np.maximum(E2 - E**2, 0.0))


def sigma_log(cas):
    """Écart-type de log k_m pour la loi log-normale du cas conductivité (médiane 1)."""
    assert cas.loi.kwds.get("scale", 1.0) == 1.0 and cas.loi.kwds.get("loc", 0.0) == 0.0
    return cas.loi.kwds["s"]


def reference(nom, resoudre, q=10):
    """E[Y] et écart-type de Y = resoudre(nu) pour le cas `nom` : exacts (source) ou par quadrature (conductivité)."""
    cas = CAS[nom]
    if nom == "source":
        return affine(resoudre, cas.loi)[:2]
    return gauss_hermite(resoudre, q, sigma_log(cas))


def noeuds_quadrature(nom, q=8):
    """Noeuds nu_i (Q, M) et poids d'une quadrature déterministe de la loi des matériaux du cas : Gauss-Hermite q^M
    tensorisée en conductivité (log k_m ~ N(0, sigma^2)) ; formule affine en source (s = 0 et s = e_m, poids None : u
    est affine en s, moments exacts avec M + 1 résolutions)."""
    if nom == "source":
        return np.vstack([np.zeros(M), np.eye(M)]), None
    x, w = np.polynomial.hermite_e.hermegauss(q)
    i = np.array(list(itertools.product(range(q), repeat=M)))
    return np.exp(sigma_log(CAS[nom]) * x[i]), np.prod((w / w.sum())[i], axis=1)


def moments_quadrature(nom, Y, poids):
    """E et écart-type de Y (Q, ...), valeurs aux noeuds de noeuds_quadrature (même calcul que affine et
    gauss_hermite, en lot)."""
    Y = np.asarray(Y, dtype=float)
    if poids is None:
        loi = CAS[nom].loi
        g = Y[1:] - Y[0]
        return Y[0] + loi.mean() * g.sum(axis=0), loi.std() * np.sqrt((g**2).sum(axis=0))
    E = np.tensordot(poids, Y, 1)
    return E, np.sqrt(np.maximum(np.tensordot(poids, Y**2, 1) - E**2, 0.0))
