"""Les deux cas étudiés, traités séparément : une seule donnée aléatoire à la fois, l'autre fixée à 1.

    - conductivité aléatoire : nu = (k_1, ..., k_M), k = k_m sur la zone m, f = 1 ;
    - source aléatoire       : nu = (s_1, ..., s_M), f = s_m sur la zone m, k = 1.

Définitions partagées par le Monte Carlo (main.py) et la réduction (main_reduction.py).
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import stats

from chaleur.modele import Chaleur1D, zones

N, M = 50, 3                                                   # noeuds intérieurs (production), zones


def suffixe_maillage(n):
    """Suffixe des fichiers de résultats du maillage à n noeuds intérieurs : "" pour la production (N = 50), "_N74"
    sinon. Les fichiers du maillage de production gardent ainsi leurs noms."""
    return "" if n == N else f"_N{n}"


def interfaces_alignees(n):
    """Les interfaces x = 1/3 et 2/3 tombent sur des noeuds si n + 1 est multiple de M. Sinon, la conductivité,
    évaluée au milieu des mailles, est décalée d'une fraction de maille : ordre 1 au lieu de 2 (docs/validation.md)."""
    return (n + 1) % M == 0


def avertir_maillage(n):
    """Message à afficher si le maillage n'aligne pas les interfaces sur des noeuds (chaîne vide sinon)."""
    if interfaces_alignees(n):
        return ""
    return (f"Attention : N + 1 = {n + 1} n'est pas multiple de {M}, les interfaces tombent entre deux noeuds "
            f"(conductivité à l'ordre 1 au lieu de 2) ; N + 1 multiple de {M} conseillé (par exemple N = 74 ou 101).")


def par_zone(x, nu):
    """nu_m sur la zone m : donnée aléatoire."""
    return nu[zones(x, M)]


def nominale(x, nu):
    """1 partout, indépendante de nu : donnée déterministe."""
    return np.ones_like(x)


def identite(nu):
    return nu


def temperature_moyenne(u):
    """Observable T = g(u) = int_0^1 u dx, par la formule des trapèzes (u nul aux bords) : T = h sum_i u_i, h = 1/(N+1).

    Dernier axe : les N noeuds intérieurs du maillage uniforme de ]0, 1[. Ordre 2 en h. Remplace l'ancienne
    définition, la moyenne des N noeuds, qui valait (N + 1) / N fois plus : biais de +2 % pour N = 50.
    Accepte aussi les tableaux JAX (référence et PINN) : une seule définition de T dans tout le projet.
    """
    u = u if hasattr(u, "shape") else np.asarray(u)
    return u.sum(axis=-1) / (u.shape[-1] + 1)


@dataclass(frozen=True)
class Cas:
    """Un cas d'étude. phi envoie nu dans la variable où l'encodeur du matériau est linéaire, phi_inv en revient."""
    titre: str
    conductivite: Callable
    source: Callable
    loi: object                                                # loi scipy.stats de chaque nu_m (iid)
    phi: Callable
    phi_inv: Callable

    def probleme(self, N=N):
        return Chaleur1D(N, self.conductivite, self.source, u0=lambda x: np.sin(np.pi * x))


CAS = {
    "conductivite": Cas("Conductivité aléatoire k_m ~ LogN(0, 0.3²), source f = 1",
                        par_zone, nominale, stats.lognorm(s=0.3), np.log, np.exp),     # log k_m ~ N(0, 0.3²)
    "source": Cas("Source aléatoire s_m ~ U(0.5, 1.5), conductivité k = 1",
                  nominale, par_zone, stats.uniform(0.5, 1.0), identite, identite),    # moyenne 1
}
