"""Métriques d'erreur communes au Monte Carlo, à la POD et aux PINN (numpy).

Trois familles :
    - champs : un modèle contre le modèle complet, sur les mêmes matériaux. Normes L2 (h sum, comme T) et Linf en x,
      puis en t (trapèzes) ;
    - statistiques : moyenne et écart-type (de T(t), de u(x, t)) contre la référence, en normes Linf et L2 ;
    - lois 1D : distances entre fonctions de répartition ou fonctions quantiles. W_p^p = int_0^1 |F^-1 - G^-1|^p dp
      (Villani, 2009, chap. 2 ; Panaretos & Zemel, 2019) : W1 est la distance de Kantorovich-Rubinstein, W2 la
      distance quadratique, KS = sup |F - G| la distance de Kolmogorov-Smirnov.

Les lois sont données par des échantillons (calcul exact entre lois empiriques) ou par des fonctions quantiles moyennées
sur L blocs de probabilité (référence à 2^20 tirages, stockée sans les tirages).
"""
import numpy as np


# --- Normes discrètes -------------------------------------------------------------------------------------------

def poids_trapezes(t):
    """Poids w_j de la formule des trapèzes sur la grille t : int f dt ≈ sum_j w_j f(t_j)."""
    t = np.asarray(t, dtype=float)
    w = np.zeros_like(t)
    w[1:] += 0.5 * np.diff(t)
    w[:-1] += 0.5 * np.diff(t)
    return w


def norme_x(e, h, p=2):
    """Norme en espace sur le dernier axe (noeuds intérieurs, champ nul au bord) : (h sum e_i^2)^1/2 ou max |e_i|."""
    e = np.asarray(e)
    return np.sqrt(h * (e**2).sum(axis=-1)) if p == 2 else np.abs(e).max(axis=-1)


def norme_t(g, t, p=2):
    """Norme en temps sur le dernier axe, grille t : (int g^2 dt)^1/2 (trapèzes) ou max |g|."""
    g = np.asarray(g)
    return np.sqrt((poids_trapezes(t) * g**2).sum(axis=-1)) if p == 2 else np.abs(g).max(axis=-1)


def norme_xt(e, h, t, p=2):
    """Norme espace-temps d'un champ e (..., len(t), N) : L2(0, 1; L2) ou max sur (x, t)."""
    if p == 2:
        return norme_t(norme_x(e, h, 2), t, 2)
    return np.abs(e).max(axis=(-2, -1))


# --- Champs : modèle contre modèle complet, mêmes matériaux -------------------------------------------------------

def erreurs_par_materiau(U, U_ref, h, t, u_eq=None, u_eq_ref=None):
    """Erreurs du champ U (n, len(t), N) contre U_ref, pour chaque matériau : dict de tableaux (n,).

    Relatives : ||e(t)||_L2x / ||u_ref(t)||_L2x maximisée en t, et ||e||_L2(0,1;L2) / ||u_ref||_L2(0,1;L2).
    Absolues : max_(x, t) |e|, et l'erreur sur l'observable T(t) = h sum u (max en t) et sur T* = T(u*).
    """
    e = U - U_ref
    d = {
        "rel. max_t L2_x": (norme_x(e, h) / norme_x(U_ref, h)).max(axis=-1),
        "rel. L2_xt": norme_xt(e, h, t) / norme_xt(U_ref, h, t),
        "abs. Linf_xt": norme_xt(e, h, t, p=np.inf),
        "abs. max_t |T - T_ref|": np.abs(h * e.sum(axis=-1)).max(axis=-1),
    }
    if u_eq is not None:
        e_eq = u_eq - u_eq_ref
        d["rel. L2_x (u*)"] = norme_x(e_eq, h) / norme_x(u_eq_ref, h)
        d["abs. Linf_x (u*)"] = norme_x(e_eq, h, p=np.inf)
        d["abs. |T* - T*_ref|"] = np.abs(h * e_eq.sum(axis=-1))
    return d


def erreurs_champs(U, U_ref, h, t, u_eq=None, u_eq_ref=None):
    """erreurs_par_materiau résumées par (moyenne, max) sur les matériaux."""
    return {k: (float(v.mean()), float(v.max()))
            for k, v in erreurs_par_materiau(U, U_ref, h, t, u_eq, u_eq_ref).items()}


def moyenne_ecart_type(X):
    """Moyenne et écart-type sans biais sur l'axe 0 (tirages), sommés par paires le long d'un axe contigu : erreur
    d'arrondi O(eps log n), au lieu de O(eps n) pour une réduction de numpy sur un axe non contigu."""
    Xt = np.ascontiguousarray(np.moveaxis(np.asarray(X, dtype=float), 0, -1))
    m = Xt.mean(axis=-1)
    return m, np.sqrt(((Xt - m[..., None])**2).sum(axis=-1) / (Xt.shape[-1] - 1))


def moyenne_ecart_type_ponderes(X, w):
    """Moyenne et écart-type d'une loi discrète : atomes X (axe 0), poids w >= 0 (normalisés à 1).

    Quadrature de E[X] et de Var X = E[(X - E X)^2] (nœuds QMC, cellules de volumes finis) : pas de correction
    n / (n - 1), qui n'a de sens que pour des tirages indépendants.
    """
    X, w = np.asarray(X, dtype=float), np.asarray(w, dtype=float)
    w = w / w.sum()
    m = np.tensordot(w, X, axes=(0, 0))
    return m, np.sqrt(np.tensordot(w, (X - m)**2, axes=(0, 0)))


# --- Statistiques contre la référence ----------------------------------------------------------------------------

def erreurs_statistique(s, s_ref, t=None, h=None):
    """Erreurs Linf et L2 (absolue et relative) d'une statistique s contre s_ref.

    s de forme (len(t),) : normes en t ; (len(t), N) : normes en (x, t) ; scalaire : écart absolu.
    """
    s, s_ref = np.asarray(s, dtype=float), np.asarray(s_ref, dtype=float)
    e = s - s_ref
    if e.ndim == 0:
        return {"abs": float(abs(e)), "rel": float(abs(e) / abs(s_ref))}
    if e.ndim == 1:
        l2, l2_ref = norme_t(e, t), norme_t(s_ref, t)
    else:
        l2, l2_ref = norme_xt(e, h, t), norme_xt(s_ref, h, t)
    linf = float(np.abs(e).max())
    return {"Linf": linf, "L2": float(l2), "Linf rel.": linf / float(np.abs(s_ref).max()), "L2 rel.": float(l2 / l2_ref)}


# --- Lois 1D -----------------------------------------------------------------------------------------------------

def wasserstein(a, b, p=1):
    """Distance W_p exacte entre les lois empiriques des échantillons a et b (tailles quelconques).

    Les fonctions quantiles empiriques sont constantes par morceaux, de sauts en i/n et j/m : on intègre
    |F_a^-1 - F_b^-1|^p exactement sur la réunion de ces points de rupture.
    """
    a, b = np.sort(np.ravel(a)), np.sort(np.ravel(b))
    n, m = len(a), len(b)
    if m % n == 0 or n % m == 0:                                    # cas des puissances de 2 : pas de fusion
        r = max(n, m) // min(n, m)
        ecart = np.repeat(a, r) - b if m >= n else a - np.repeat(b, r)
        return float(np.mean(np.abs(ecart)**p) ** (1 / p))
    u = np.union1d(np.arange(n + 1) / n, np.arange(m + 1) / m)
    milieu, poids = 0.5 * (u[:-1] + u[1:]), np.diff(u)
    ia, ib = np.minimum((milieu * n).astype(int), n - 1), np.minimum((milieu * m).astype(int), m - 1)
    return float(np.sum(poids * np.abs(a[ia] - b[ib])**p) ** (1 / p))


def kolmogorov_smirnov(a, b):
    """Distance de Kolmogorov-Smirnov exacte sup_y |F_a(y) - F_b(y)| entre deux lois empiriques."""
    a, b = np.sort(np.ravel(a)), np.sort(np.ravel(b))
    y = np.concatenate([a, b])
    return float(np.abs(np.searchsorted(a, y, "right") / len(a) - np.searchsorted(b, y, "right") / len(b)).max())


def quantiles_moyens(x, L=2**14):
    """Fonction quantile moyennée par blocs, Q_i = L int_{i/L}^{(i+1)/L} F_n^-1(p) dp, i < L (axe 0 = tirages).

    Pour n multiple de L : moyenne de chaque bloc de n / L valeurs triées. Pour L multiple de n : chaque valeur triée
    répétée L / n fois (représentation exacte). Q est croissante, de moyenne celle de l'échantillon.
    """
    s = np.sort(np.asarray(x, dtype=float), axis=0)
    n = s.shape[0]
    if n % L == 0:
        return s.reshape(L, n // L, *s.shape[1:]).mean(axis=1)
    if L % n == 0:
        return np.repeat(s, L // n, axis=0)
    c = np.concatenate([np.zeros((1,) + s.shape[1:]), np.cumsum(s, axis=0)]) / n    # int_0^{j/n} F_n^-1, j <= n
    p = np.arange(L + 1) * (n / L)                                                 # bornes des blocs, en unités 1/n
    j = np.minimum(np.floor(p).astype(int), n - 1)
    fr = (p - j).reshape(-1, *([1] * (s.ndim - 1)))
    return L * np.diff(c[j] + fr * s[j] / n, axis=0)


def quantiles_moyens_ponderes(x, w, L=2**14):
    """Fonction quantile moyennée par blocs d'une loi discrète pondérée : atomes x (axe 0), poids w >= 0.

    Q_i = L int_{i/L}^{(i+1)/L} F^-1(p) dp, avec F^-1 = x_(j) sur [P_(j-1), P_j[ (poids cumulés des atomes triés).
    Calcul par recouvrement exact des intervalles des atomes et des blocs (pas de différence de cumuls, qui
    multiplierait l'arrondi par L). Poids égaux 1/n : redonne quantiles_moyens(x, L). Poids multiples de 1/L : Q est
    la loi exacte (W_p et KS entre deux telles lois sont exacts). x et w de même forme ; w peut aussi être (n,) pour
    des atomes x (n, ...) : une loi par colonne.
    """
    x, w = np.asarray(x, dtype=float), np.asarray(w, dtype=float)
    if w.ndim == 1 and x.ndim > 1:
        w = w.reshape(len(x), *([1] * (x.ndim - 1)))
    w = np.broadcast_to(w, x.shape)
    if x.ndim > 1:
        x2, w2 = x.reshape(len(x), -1), w.reshape(len(x), -1)
        Q = [quantiles_moyens_ponderes(x2[:, k], w2[:, k], L) for k in range(x2.shape[1])]
        return np.stack(Q, axis=1).reshape(L, *x.shape[1:])
    if np.any(w < 0) or not w.sum() > 0:
        raise ValueError("poids négatifs ou tous nuls")
    o = np.argsort(x, kind="stable")
    x, P = x[o], np.cumsum(w[o])
    P = P / P[-1]                                                    # fins des intervalles des atomes
    u = np.unique(np.concatenate([[0.0], P[:-1], np.arange(1, L) / L, [1.0]]))
    milieu, longueur = 0.5 * (u[:-1] + u[1:]), np.diff(u)
    atome = np.minimum(np.searchsorted(P, milieu, side="right"), len(x) - 1)
    bloc = np.minimum((milieu * L).astype(int), L - 1)
    return L * np.bincount(bloc, weights=longueur * x[atome], minlength=L)


def wasserstein_quantiles(Qa, Qb, p=1):
    """W_p entre deux lois données par leurs fonctions quantiles moyennées (même L, axe 0).

    Égale à W_p entre les lois empiriques si L est un multiple des deux tailles d'échantillon, minorante sinon (Jensen).
    """
    return (np.mean(np.abs(np.asarray(Qa) - np.asarray(Qb))**p, axis=0)) ** (1 / p)


def ks_quantiles(Qa, Qb):
    """Kolmogorov-Smirnov entre deux lois à L atomes égaux (fonctions quantiles moyennées 1D) : résolution 1/L."""
    assert np.ndim(Qa) == np.ndim(Qb) == 1
    return kolmogorov_smirnov(Qa, Qb)


def distances_lois(a, b, sigma=None):
    """W1, W2 et KS exacts entre les échantillons a et b, et W1 / sigma (sigma : écart-type de référence)."""
    d = {"W1": wasserstein(a, b, 1), "W2": wasserstein(a, b, 2), "KS": kolmogorov_smirnov(a, b)}
    if sigma is not None:
        d["W1/sigma"] = d["W1"] / sigma
    return d


# --- Prédictions asymptotiques pour l'erreur de Monte Carlo ------------------------------------------------------

def integrale_J(x):
    """J = int sqrt(F (1 - F)) dy de la loi empirique de x : E W1(F_n, F) ≈ sqrt(2 / pi) J / sqrt(n).

    sqrt(n) (F_n - F) tend vers un pont brownien B(F) et W1 = int |F_n - F| dy (del Barrio, Giné & Matrán, 1999).
    """
    s = np.sort(np.ravel(x))
    F = np.arange(1, len(s)) / len(s)
    return float(np.sum(np.sqrt(F * (1 - F)) * np.diff(s)))


ESPERANCE_KS = np.sqrt(np.pi / 2) * np.log(2)       # E sup |B| = 0.8687... (loi de Kolmogorov) : E KS ≈ 0.87 / sqrt(n)
