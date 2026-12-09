"""Modèle complet en JAX, par lots de matériaux (CPU ou GPU) : même discrétisation que chaleur.modele.Chaleur1D.

Sert au Monte Carlo de référence (main_reference.py) et de modèle complet pour valider les PINN.

Pour nu fixé, du/dt = A(nu) u + b(nu) est linéaire à coefficients constants. Sur une grille uniforme de pas dt,

    u(t + dt) = u* + E (u(t) - u*),   E = exp(dt A(nu)),   u* = -A(nu)^{-1} b(nu),

est la solution exacte du système semi-discret : pas d'erreur en temps, contrairement au BDF de production
(rtol = 1e-6). E est calculée par Padé et élévation au carré (jax.scipy.linalg.expm, Higham, 2005), en lot.
Tout est en float64 : la référence doit être bien plus précise que ce qu'elle sert à valider.
"""
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np


class ChaleurJAX:
    """Modèle complet du problème pb (Chaleur1D) aux instants t (grille uniforme), vectorisé sur les matériaux."""

    def __init__(self, pb, t):
        t = np.asarray(t, dtype=float)
        pas = np.diff(t)
        if not np.allclose(pas, pas[0], rtol=1e-10, atol=0.0):
            raise ValueError("grille en temps uniforme requise (intégration exacte à pas constant)")
        self.pb, self.t, self.dt = pb, t, float(pas[0])
        self.u0 = jnp.asarray(pb.u0, dtype=jnp.float64)
        self.resoudre = jax.jit(self._resoudre)

    def operateur(self, nu):
        """A(nu) dense (N x N) et b(nu) pour un matériau : mêmes formules que Chaleur1D.operateur."""
        pb, h2 = self.pb, self.pb.h**2
        k = jnp.asarray(pb.conductivite(pb.xm, nu), dtype=jnp.float64)      # conductivité des N + 1 mailles
        A = jnp.diag(-(k[:-1] + k[1:]) / h2) + jnp.diag(k[1:-1] / h2, 1) + jnp.diag(k[1:-1] / h2, -1)
        b = jnp.asarray(pb.source(pb.x, nu), dtype=jnp.float64)
        b = b.at[0].add(k[0] * pb.ug / h2).at[-1].add(k[-1] * pb.ud / h2)    # conditions de Dirichlet
        return A, b

    def _resoudre(self, nus):
        """Trajectoires (n, len(t), N) et équilibres (n, N) pour un lot de matériaux nus (n, M)."""
        A, b = jax.vmap(self.operateur)(nus)
        u_eq = -jnp.linalg.solve(A, b[..., None])[..., 0]
        E = jax.scipy.linalg.expm(self.dt * A)

        def pas(u, _):
            u = u_eq + jnp.einsum("nij,nj->ni", E, u - u_eq)
            return u, u

        u0 = jnp.broadcast_to(self.u0, u_eq.shape)
        _, U = jax.lax.scan(pas, u0, None, length=len(self.t) - 1)
        return jnp.concatenate([u0[None], U]).swapaxes(0, 1), u_eq

    def trajectoires(self, nus, paquet=2**12):
        """Comme resoudre, par paquets de taille fixe (une seule compilation), en tableaux numpy."""
        sorties = [self.resoudre(lot) for lot in paquets(nus, paquet)]
        n = len(nus)
        return (np.concatenate([np.asarray(U) for U, _ in sorties])[:n],
                np.concatenate([np.asarray(u) for _, u in sorties])[:n])


def paquets(nus, taille):
    """Découpe nus (n, M) en lots de `taille` lignes ; le dernier est complété en répétant sa dernière ligne."""
    nus = np.asarray(nus, dtype=float)
    for i in range(0, len(nus), taille):
        lot = nus[i:i + taille]
        if len(lot) < taille:
            lot = np.concatenate([lot, np.repeat(lot[-1:], taille - len(lot), axis=0)])
        yield jnp.asarray(lot)


def appareil():
    """Description courte du matériel de calcul JAX, pour les journaux."""
    d = jax.devices()
    return f"{jax.default_backend()} : {len(d)} × {d[0].device_kind}"
