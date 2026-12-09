"""Solutions de référence du problème continu (et non du modèle discret N = 50), pour juger les PINN.

Le PINN approche l'EDP continue ; le modèle complet de production a sa propre erreur de discrétisation : O(h^2) en
conductivité, O(h) en source (source prise aux noeuds, docs/validation.md §3.1). On compare donc aussi le PINN à :
    - l'équilibre exact, dans les deux cas : sur la zone m, k_m u'' = -f_m, donc u* est quadratique par morceaux ; ses
      2M constantes viennent de u(0) = u(1) = 0 et de la continuité de u et du flux k u' aux interfaces ;
    - le transitoire exact du cas source (k = 1) : série en sin(j pi x), u = u* + sum_j c_j exp(-j^2 pi^2 t) sin(j pi x) ;
    - le transitoire du cas conductivité : différences finies fines (N + 1 = 6 x 51, interfaces et noeuds de production
      sur des noeuds, ordre 2, erreur 36 fois plus petite qu'à N = 50), exactes en temps (chaleur/solveurs_jax.py).
"""
import numpy as np

from chaleur.cas import CAS, M


def donnees_par_zone(cas, nus):
    """Conductivité et source de chaque zone, (n, M) chacune : les deux cas sont constants par zone."""
    xc = (np.arange(M) + 0.5) / M
    nus = np.atleast_2d(nus)
    k = np.array([cas.conductivite(xc, nu) for nu in nus], dtype=float)
    f = np.array([cas.source(xc, nu) for nu in nus], dtype=float)
    return k, f


def coefficients_equilibre(k, f):
    """u*(x) = -f_m / (2 k_m) x^2 + a_m x + b_m sur la zone m = [m/M, (m+1)/M] : (a, b), (n, M) chacun.

    Équations : b_0 = 0 ; a_{M-1} + b_{M-1} = f_{M-1} / (2 k_{M-1}) ; en x_i = i/M, continuité de u et du flux k u'.
    """
    k, f = np.atleast_2d(k), np.atleast_2d(f)
    n = len(k)
    A, c = np.zeros((n, 2 * M, 2 * M)), np.zeros((n, 2 * M))
    A[:, 0, M] = 1.0                                                     # u(0) = b_0 = 0
    A[:, 1, M - 1] = A[:, 1, 2 * M - 1] = 1.0                            # u(1) = 0
    c[:, 1] = f[:, -1] / (2 * k[:, -1])
    for i in range(1, M):
        xi, g, d = i / M, i - 1, i                                       # interface entre les zones g et d
        r = 2 * i
        A[:, r, g], A[:, r, M + g], A[:, r, d], A[:, r, M + d] = xi, 1.0, -xi, -1.0          # continuité de u
        c[:, r] = (f[:, g] / (2 * k[:, g]) - f[:, d] / (2 * k[:, d])) * xi**2
        A[:, r + 1, g], A[:, r + 1, d] = k[:, g], -k[:, d]                                    # continuité du flux
        c[:, r + 1] = (f[:, g] - f[:, d]) * xi
    sol = np.linalg.solve(A, c[..., None])[..., 0]
    return sol[:, :M], sol[:, M:]


def equilibre_exact(k, f, x):
    """u*(x) exact aux points x, pour chaque matériau (lignes de k et f) : (n, len(x))."""
    k, f = np.atleast_2d(k), np.atleast_2d(f)
    a, b = coefficients_equilibre(k, f)
    m = np.minimum((np.asarray(x) * M).astype(int), M - 1)
    x = np.asarray(x)[None, :]
    return -f[:, m] / (2 * k[:, m]) * x**2 + a[:, m] * x + b[:, m]


def T_equilibre_exact(k, f):
    """T* = int_0^1 u*(x) dx exact (intégrale du polynôme de chaque zone) : (n,)."""
    k, f = np.atleast_2d(k), np.atleast_2d(f)
    a, b = coefficients_equilibre(k, f)
    g, d = np.arange(M) / M, np.arange(1, M + 1) / M
    return (-f / (6 * k) * (d**3 - g**3) + a / 2 * (d**2 - g**2) + b * (d - g)).sum(axis=1)


def transitoire_source_exact(s, x, t):
    """u(x, t) exact pour k = 1, f = s_m sur la zone m, u0 = sin(pi x) : (n, len(t), len(x)).

    u = u* + sum_j (delta_j1 - f_j / (j pi)^2) exp(-(j pi)^2 t) sin(j pi x), f_j = 2 int f sin(j pi x) dx
      = 2 / (j pi) sum_m s_m (cos(j pi x_m) - cos(j pi x_{m+1})). En t = 0, u = u0 exactement ; pour t > 0, la série
    est tronquée quand exp(-(j pi)^2 t_min) < 1e-18 (au plus 4000 termes).
    """
    s, x, t = np.atleast_2d(s), np.asarray(x, dtype=float), np.asarray(t, dtype=float)
    t_min = t[t > 0].min() if np.any(t > 0) else 1.0
    J = int(min(4000, max(64, np.ceil(np.sqrt(42 / (np.pi**2 * t_min))))))
    j = np.arange(1, J + 1)
    bords = np.arange(M + 1) / M
    fj = 2 / (j * np.pi) * (s[:, :, None] * (np.cos(np.pi * np.outer(bords[:-1], j))
                                             - np.cos(np.pi * np.outer(bords[1:], j)))[None]).sum(axis=1)
    cj = (j == 1) - fj / (j * np.pi)**2                                                       # (n, J)
    u_eq = equilibre_exact(np.ones_like(s), s, x)                                             # (n, len(x))
    decroissance = np.exp(-np.outer(t, (j * np.pi)**2))                                        # (len(t), J)
    U = u_eq[:, None, :] + np.einsum("nj,tj,xj->ntx", cj, decroissance, np.sin(np.pi * np.outer(x, j)))
    U[:, t == 0, :] = np.sin(np.pi * x)
    return U


def transitoire_fin(cas, nus, t, facteur=6, paquet=64):
    """Différences finies fines (N + 1 = 51 x facteur), exactes en temps, aux noeuds de production : (n, len(t), 50)."""
    from chaleur.solveurs_jax import ChaleurJAX                         # JAX seulement si on s'en sert
    N_fin = 51 * facteur - 1
    U, _ = ChaleurJAX(cas.probleme(N=N_fin), t).trajectoires(nus, paquet=paquet)
    return U[:, :, facteur - 1::facteur]


def reference_continue(nom, nus, x, t):
    """Référence du problème continu aux noeuds x (de production) et instants t : trajectoires (n, len(t), len(x)),
    équilibres (n, len(x)) et description de la méthode utilisée pour le transitoire."""
    cas = CAS[nom]
    k, f = donnees_par_zone(cas, nus)
    u_eq = equilibre_exact(k, f, x)
    if nom == "source" and np.all(k == 1):
        return transitoire_source_exact(f, x, t), u_eq, "série exacte"
    assert np.allclose(x, np.arange(1, 51) / 51), "transitoire fin : noeuds de production attendus"
    return transitoire_fin(cas, nus, t), u_eq, "différences finies fines (N + 1 = 306)"
