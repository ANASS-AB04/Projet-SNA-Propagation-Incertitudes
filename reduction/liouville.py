"""Propagation d'incertitude par l'équation de Liouville réduite (support d'Iollo, p. 2-3) : POD ou PINN.

La loi jointe de (u, nu) est transportée par d_t P + div_u(V P) = 0. Dans un plan latent z = E_u(u) (d_u = 2), pour
chaque matériau fixé nu_q, la loi conditionnelle suit

    d_t p_q + div_z(f(z, nu_q) p_q) = 0,   p_q(0) = delta_{z0},   et   mu_t ≈ sum_q w_q p_q(t)

- matériaux (MateriauxLatents) : nœuds de quadrature nu_q et poids w_q, par exemple QMC de Sobol brouillé (Owen, 1997) ;
- transport exact (Caracteristiques) : l'état initial est fixé, donc p_q(t) = delta_{z(t; nu_q)} (p. 3). Vaut pour tout
  ModeleParametrique (complet, POD, PINN), sans grille ni CFL ;
- transport en volumes finis (VolumesFinis) : schéma upwind conservatif sous CFL de main_liouville.py, à opérations
  identiques (gaussienne initiale de largeur 2 dz autour de z0) ;
- équilibre : mu_inf ≈ sum_q w_q delta_{z*(nu_q)}, par la carte d'équilibre nu -> z*(nu) ;
- statistiques de T(t) = g(D_u(z)) (trapèzes), de u(x, t) et de T*, et erreurs contre le Monte Carlo de référence
  (2^20 tirages du modèle complet, main_reference.py) : Statistiques, ErreursReference.

Dynamiques latentes (DynamiqueLatente) : f(z, nu) = A(p) z + c(p), affine en ses paramètres p (DynamiqueAffine).
- GalerkinPOD : projection de Galerkin du modèle complet sur la POD (intrusive), p = nu~ = D_nu(E_nu(nu)) ;
- InferenceOperateurs : opérateurs appris sur les trajectoires du PINN et leurs dérivées en temps (non intrusive,
  Peherstorfer & Willcox, 2016), p = nu.
"""
import itertools
import time
from abc import abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.linalg import expm
from scipy.stats.qmc import Sobol

from chaleur import metriques as met
from chaleur.cas import CAS, M, N, suffixe_maillage, temperature_moyenne
from chaleur.monte_carlo import tirer
from reduction.lineaire import POD
from reduction.modeles import ModeleParametrique, RESULTATS

L_QUANTILES = 2**14                                    # blocs des fonctions quantiles, comme la référence


# --- Matériaux ------------------------------------------------------------------------------------------------------

class MateriauxLatents:
    """Nœuds de quadrature nu_q (Q, M) de la loi des matériaux et leurs poids w_q (de somme 1).

    Les matériaux latents eta_q = E_nu(nu_q) du support s'en déduisent dans chaque dynamique (GalerkinPOD) ; une
    dynamique qui prend nu entier (InferenceOperateurs, PINN) n'a pas besoin de les réduire : les nu_q sont des
    nœuds de quadrature, pas une dimension de la grille.
    """

    def __init__(self, nus, poids=None, nom=None):
        self.nus = np.atleast_2d(np.asarray(nus, dtype=float))
        n = len(self.nus)
        self.poids = np.full(n, 1 / n) if poids is None else np.asarray(poids, dtype=float) / np.sum(poids)
        self.nom = nom or f"{n} matériaux"

    def __len__(self):
        return len(self.nus)

    @classmethod
    def qmc(cls, cas, m, graine=0):
        """2^m points de Sobol brouillés (Owen, 1997), envoyés sur la loi par sa fonction quantile ; poids 2^-m."""
        u = Sobol(d=M, scramble=True, rng=graine).random_base2(m)
        if np.any((u <= 0) | (u >= 1)):
            raise ValueError("point de Sobol au bord de ]0, 1[ : changer de graine")
        return cls(cas.loi.ppf(u), nom=f"QMC (Sobol brouillé, Q = 2^{m})")

    @classmethod
    def echantillon(cls, nus):
        """Tirages donnés (par exemple les 20 matériaux de test de main_liouville.py), poids égaux."""
        return cls(nus, nom=f"{len(nus)} tirages")

    @classmethod
    def grille(cls, cas, k, a=4.5, variance_unite=False):
        """Grille tensorielle k^M de matériaux latents eta = p(nu), l'entrée matériau des décodeurs conditionnés
        (reduction/pinn.loi_jax : p = (phi(nu) - m) / s), et nu = phi^-1(m + s eta) :
        - log-normale (conductivité) : eta_m ~ N(0, 1) ; k points équidistants de [-a, a] (pas h = 2a / (k - 1)),
          poids exp(-eta^2 / 2) normalisés (somme 1) : gaussienne tronquée et normalisée. C'est la règle des trapèzes
          sur R, géométrique en 1/h^2 pour une gaussienne (Trefethen & Weideman, 2014 ; formule de Poisson, k pair :
          var(eta) - 1 = 2 (2 pi / h)^2 exp(-2 pi^2 / h^2) au premier ordre), restreinte aux nœuds de [-a, a] : la
          masse des nœuds au-delà, à peu près celle de la queue au-delà de a + h/2, est perdue. Variance de eta à
          a = 4,5 : erreur 5,5e-2 (k = 6), 3,1e-4 (k = 8), 6e-6 (k = 10, la troncature) ;
        - uniforme (source) : eta_m ~ U(-sqrt 3, sqrt 3), la vraie loi, déjà bornée : k milieux de mailles, poids
          égaux (a ne sert pas) ; variance de la grille 1 - 1/k^2.
        variance_unite : grille dilatée pour que chaque eta_m discret ait la variance 1 de la loi exacte.
        """
        from reduction.pinn import constantes_normalisation          # JAX seulement si on s'en sert
        m, s = constantes_normalisation(cas)
        if cas.loi.dist.name == "lognorm":
            eta, w = np.linspace(-a, a, k), np.exp(-0.5 * np.linspace(-a, a, k)**2)
            nom = f"grille {k}^{M}, gaussienne tronquée à ±{a:g}"
        else:
            eta, w = np.sqrt(3) * ((np.arange(k) + 0.5) * 2 / k - 1), np.ones(k)
            nom = f"grille {k}^{M}, loi uniforme (milieux)"
        w = w / w.sum()
        if variance_unite:
            var = np.sum(w * eta**2)
            if var < 0.25:
                raise ValueError(f"grille {k} points sur ±{a:g} : variance discrète {var:.1e}, la dilater à 1 "
                                 "enverrait les nœuds extrêmes à ±{:.0f} (prendre k plus grand ou a plus petit)"
                                 .format(a / np.sqrt(var)))
            eta = eta / np.sqrt(var)
            nom += ", variance 1"
        i = np.array(list(itertools.product(range(k), repeat=M)))
        obj = cls(cas.phi_inv(m + s * eta[i]), np.prod(w[i], axis=1), nom)
        obj.eta = eta[i]
        return obj


# --- Dynamiques latentes --------------------------------------------------------------------------------------------

class DynamiqueLatente(ModeleParametrique):
    """Dynamique réduite dz/dt = f(z, nu) dans un plan latent (d_u = 2), décodée par u = D_u(z).

    C'est aussi un ModeleParametrique : trajectoires et équilibres latents exacts, puis décodés.
    """
    conditionne = False                                 # décodeur sans le matériau : decoder(z)

    z0 = None                                          # état initial latent, commun à tous les matériaux

    @abstractmethod
    def decoder(self, z):
        """u = D_u(z) ; dernier axe : d_u -> N."""

    @abstractmethod
    def encoder(self, u):
        """z = E_u(u) ; dernier axe : N -> d_u."""

    @abstractmethod
    def vitesse(self, z, nus):
        """f(z, nu_q) aux points z (..., d_u), communs à tous les matériaux : tableau (Q, ..., d_u)."""

    @abstractmethod
    def trajectoires_latentes(self, nus, t):
        """z(t; nu_q) exactes : tableau (Q, len(t), d_u)."""

    @abstractmethod
    def equilibres_latents(self, nus):
        """z*(nu_q), f(z*, nu_q) = 0 : tableau (Q, d_u)."""

    def trajectoires(self, nus, t):
        return self.decoder(self.trajectoires_latentes(nus, t))

    def equilibres(self, nus):
        return self.decoder(self.equilibres_latents(nus))

    def fermeture(self, source, nus, t):
        """Hypothèse essentielle (p. 2) : les variables latentes suffisent-elles à prédire leur évolution ?

        Compare la dynamique au modèle `source` dont elle est issue (complet pour Galerkin, PINN pour l'inférence),
        sur les matériaux nus : la projection D_u(E_u(u)) est la meilleure approximation possible dans le plan ; si la
        dynamique fait aussi bien, la fermeture ne coûte rien. Moyenne et max sur les matériaux.
        """
        U, U_eq = source.resoudre(nus, t)
        Up, Ups = self.decoder(self.encoder(U)), self.decoder(self.encoder(U_eq))
        Ud, Uds = self.trajectoires(nus, t), self.equilibres(nus)
        rel = lambda V: (np.linalg.norm(V - U, axis=-1) / np.linalg.norm(U, axis=-1)).max(axis=-1)
        dT = lambda V: np.abs(temperature_moyenne(V) - temperature_moyenne(U)).max(axis=-1)
        dTs = lambda V: np.abs(temperature_moyenne(V) - temperature_moyenne(U_eq))
        d = {"projection : rel. max_t L2_x": rel(Up), "dynamique : rel. max_t L2_x": rel(Ud),
             "projection : max_t |dT|": dT(Up), "dynamique : max_t |dT|": dT(Ud),
             "projection : |dT*|": dTs(Ups), "dynamique : |dT*|": dTs(Uds)}
        return {k: (float(v.mean()), float(v.max())) for k, v in d.items()}


class DynamiqueAffine(DynamiqueLatente):
    """f(z, nu) = A(p) z + c(p), avec A(p) = A0 + sum_m p_m A_m et c(p) = c0 + sum_m p_m c_m, p = parametres(nu).

    Les sous-classes fixent A0 (d, d), Am (P, d, d), c0 (d,), cm (P, d), z0 et decoder. La trajectoire latente est
    exacte : z(t) = z* + exp(A t) (z0 - z*), exponentielle par Padé en lot (A quelconque, non symétrique compris).
    """

    @abstractmethod
    def parametres(self, nus):
        """p(nu_q) : tableau (Q, P)."""

    def operateurs(self, nus):
        p = self.parametres(np.atleast_2d(nus))
        return self.A0 + np.einsum("qm,mij->qij", p, self.Am), self.c0 + p @ self.cm

    def vitesse(self, z, nus):
        A, c = self.operateurs(nus)
        z = np.asarray(z)
        return np.einsum("qij,...j->q...i", A, z) + c.reshape(len(c), *([1] * (z.ndim - 1)), -1)

    def vitesse_materiaux(self, Z, nus):
        """f(z_q, nu_q) en des points propres à chaque matériau, Z (Q, ..., d_u)."""
        A, c = self.operateurs(nus)
        Z = np.asarray(Z)
        return np.einsum("qij,q...j->q...i", A, Z) + c.reshape(len(c), *([1] * (Z.ndim - 2)), -1)

    def equilibres_latents(self, nus):
        A, c = self.operateurs(nus)
        return np.linalg.solve(A, -c[..., None])[..., 0]

    def trajectoires_latentes(self, nus, t):
        A, c = self.operateurs(nus)
        zs = np.linalg.solve(A, -c[..., None])[..., 0]
        E = expm(A[:, None] * np.asarray(t, dtype=float)[None, :, None, None])         # (Q, len(t), d, d)
        return zs[:, None, :] + np.einsum("qtij,qj->qti", E, self.z0 - zs)

    def stabilite(self, nus):
        """max_i Re lambda_i(A(p(nu_q))), (Q,) : < 0 si l'équilibre est attractif."""
        return np.linalg.eigvals(self.operateurs(nus)[0]).real.max(axis=-1)


class GalerkinPOD(DynamiqueAffine):
    """Galerkin POD + sous-espace actif de reduction/modeles.ModelePOD (intrusif) : le réduit de main_liouville.py.

    p = nu~ = D_nu(E_nu(nu)) ; opérateurs projetés A_m = V^T A_m V (décomposition affine) ; trajectoires exactes de
    ModelePOD (A symétrique : diagonalisation).
    """

    def __init__(self, modele):
        self.modele, self.pod = modele, modele.rom.pod
        self.A0, self.Am, self.c0, self.cm, self.z0 = modele.A0, modele.Am, modele.c0, modele.cm, modele.z0

    def __str__(self):
        return f"POD-Galerkin (d_u = {self.modele.d_u}, d_nu = {self.modele.d_nu})"

    def parametres(self, nus):
        materiau = self.modele.rom.materiau
        return materiau.decoder(materiau.encoder(np.atleast_2d(nus)))

    def decoder(self, z):
        return self.pod.decoder(z)

    def encoder(self, u):
        return self.pod.encoder(u)

    def trajectoires_latentes(self, nus, t):
        return self.modele.trajectoires_latentes(nus, t)

    def equilibres_latents(self, nus):
        return self.modele.equilibres_latents(nus)


def regresseurs(nus, Z):
    """phi(z, nu) = (p ⊗ z, p), p = (1, nu) : f(z, nu) = A(nu) z + c(nu) = O^T phi(z, nu), affine en nu.

    nus (n, M), Z (n, nt, d) : tableau (n, nt, (M + 1)(d + 1)).
    """
    p = np.concatenate([np.ones((len(nus), 1)), np.asarray(nus, dtype=float)], axis=1)
    pz = (p[:, None, :, None] * Z[:, :, None, :]).reshape(*Z.shape[:2], -1)
    return np.concatenate([pz, np.broadcast_to(p[:, None, :], (*Z.shape[:2], p.shape[1]))], axis=-1)


def inferer_operateurs(nus, Z, dZ, poids=None):
    """Inférence d'opérateurs (Peherstorfer & Willcox, 2016) : moindres carrés
    min sum_ij w_j |dZ_ij - A(nu_i) Z_ij - c(nu_i)|^2.

    nus (n, M), Z et dZ (n, nt, d) : états latents et dérivées en temps ; poids w (nt,) des instants (quadrature en
    temps), uniformes par défaut. Colonnes normalisées avant lstsq. Renvoie A0 (d, d), Am (M, d, d), c0 (d,), cm (M, d).
    """
    d, P1 = Z.shape[-1], len(nus[0]) + 1
    r = np.ones((1, Z.shape[1], 1)) if poids is None else np.sqrt(np.asarray(poids, dtype=float))[None, :, None]
    Phi = (regresseurs(nus, Z) * r).reshape(-1, P1 * (d + 1))
    echelle = np.linalg.norm(Phi, axis=0)
    O = np.linalg.lstsq(Phi / echelle, (dZ * r).reshape(-1, d), rcond=None)[0] / echelle[:, None]
    A = O[:P1 * d].reshape(P1, d, d).transpose(0, 2, 1)                    # A_m[r, j] = O[m d + j, r]
    c = O[P1 * d:]                                                          # c_m[r] = O[P1 d + m, r]
    return A[0], A[1:], c[0], c[1:]


def derivees_temps_pinn(modele, nus, t, paquet=64):
    """u_theta et d_t u_theta du PINN transitoire aux noeuds modele.x : deux tableaux (n, len(t), N).

    Dérivée exacte par différentiation automatique en mode direct (jax.jvp sur PINN.u) ; t > 0 (entrée sqrt(t)).
    """
    import jax                                                          # float64 déjà activé par reduction.pinn
    import jax.numpy as jnp
    pinn = modele.tr
    if not hasattr(modele, "_u_et_ut"):
        def un(params, p, x, t):
            g = lambda s, xx: jax.jvp(lambda r: pinn.u(params, xx, r, p), (s,), (jnp.ones_like(s),))
            return jax.vmap(jax.vmap(g, (None, 0)), (0, None))(t, x)
        modele._u_et_ut = jax.jit(jax.vmap(un, (None, 0, None, None)))
    t = np.asarray(t, dtype=float)
    if np.any(t <= 0):
        raise ValueError("d_t u_theta n'est défini que pour t > 0 (entrée sqrt(t) du réseau)")
    x, tt = jnp.asarray(modele.x, pinn.dt), jnp.asarray(t, pinn.dt)
    p = pinn.normaliser(jnp.asarray(nus, pinn.dt))
    U, Ut = [], []
    for i in range(0, len(p), paquet):
        lot = p[i:i + paquet]
        if len(lot) < paquet:                                           # taille fixe : une seule compilation
            lot = jnp.concatenate([lot, jnp.repeat(lot[-1:], paquet - len(lot), axis=0)])
        u, ut = modele._u_et_ut(modele.p_tr, lot, x, tt)
        U.append(np.asarray(u, dtype=float))
        Ut.append(np.asarray(ut, dtype=float))
    n = len(p)
    return np.concatenate(U)[:n], np.concatenate(Ut)[:n]


class InferenceOperateurs(DynamiqueAffine):
    """Dynamique latente apprise sur le PINN, sans aucune simulation (non intrusive) : la « voie 2 » du PINN.

    1. plan latent : POD (d_u = 2) des clichés u_theta(x, t; nu) aux instants de production, pour n_app matériaux
       tirés de la loi (comme la POD du modèle complet, sans simulation) ;
    2. données : z = V^T (u_theta - ubar) et sa dérivée exacte z' = V^T d_t u_theta (différentiation automatique) aux
       instants t = s^2, s = 1/n, ..., 1 (plus denses au début, où la dynamique est rapide) ;
    3. moindres carrés : z' ≈ A(nu) z + c(nu), affine en nu comme l'opérateur de la chaleur (même forme que la
       Galerkin POD), 2 (d_u + 1)(M + 1) = 24 coefficients (inferer_operateurs). L'écart est intégré en temps,
       int_0^1 |z' - f|^2 dt, avec les poids 2 s / n de dt = 2 s ds : sans eux (poids uniformes en s), la couche
       initiale, où la fermeture à deux modes est la moins bonne, pèserait trop (en conductivité, erreur sur T(t)
       et T* plus grande) ;
    4. trajectoires exactes de l'EDO apprise, équilibre z*(nu) = -A(nu)^-1 c(nu) : la carte d'équilibre du support.
    Le matériau n'est pas réduit (p = nu) : appris sur n_app matériaux, la dynamique est validée sur d'autres
    (fermeture, residu).
    """

    def __init__(self, modele, n_app=400, instants=200, graine=1, d_u=2, t_pod=np.linspace(0, 1, 51)):
        cas = CAS[modele.nom]
        self.modele, self.n_app = modele, n_app
        self.nus_app = tirer([cas.loi] * M, n_app, graine)
        self.pod = POD(modele.trajectoires(self.nus_app, t_pod), d_u)
        self.z0 = self.pod.encoder(cas.probleme(len(modele.x)).u0)            # maillage du modèle
        s = np.arange(1, instants + 1) / instants
        self.t_app, self.poids_t = s**2, 2 * s / instants                  # t = s^2, int_0^1 . dt ≈ sum 2 s_j / n
        Z, dZ = self.donnees(self.nus_app)
        self.A0, self.Am, self.c0, self.cm = inferer_operateurs(self.nus_app, Z, dZ, self.poids_t)
        self.residu_apprentissage = self.residu(self.nus_app, Z, dZ)

    def __str__(self):
        return f"PINN -> POD (d_u = {self.pod.V.shape[1]}) + dynamique apprise"

    def parametres(self, nus):
        return np.atleast_2d(np.asarray(nus, dtype=float))

    def decoder(self, z):
        return self.pod.decoder(z)

    def encoder(self, u):
        return self.pod.encoder(u)

    def donnees(self, nus, t=None):
        """z = E_u(u_theta) et z' = V^T d_t u_theta aux instants t (par défaut ceux de l'apprentissage)."""
        U, Ut = derivees_temps_pinn(self.modele, nus, self.t_app if t is None else t)
        return self.encoder(U), Ut @ self.pod.V

    def residu(self, nus, Z=None, dZ=None):
        """Résidu relatif de la dynamique sur les dérivées du PINN, intégré en temps comme l'apprentissage :
        (sum w_j |z' - f(z, nu)|^2 / sum w_j |z'|^2)^1/2."""
        if Z is None:
            Z, dZ = self.donnees(nus)
        r = np.sqrt(self.poids_t)[None, :, None]
        return float(np.linalg.norm(r * (dZ - self.vitesse_materiaux(Z, nus))) / np.linalg.norm(r * dZ))


# --- Statistiques et erreurs contre la référence --------------------------------------------------------------------

@dataclass
class Statistiques:
    """Moments et lois de T(t), de u(x, t) et de T* d'une propagation (ou de la référence).

    Q_T (L, len(t)) et Q_Teq (L,) : fonctions quantiles moyennées sur L blocs (chaleur/metriques.py).
    """
    nom: str
    t: np.ndarray
    E_T: np.ndarray
    sd_T: np.ndarray
    Q_T: np.ndarray
    E_u: np.ndarray
    sd_u: np.ndarray
    E_Teq: float
    sd_Teq: float
    Q_Teq: np.ndarray
    E_ueq: np.ndarray
    sd_ueq: np.ndarray
    duree: float = 0.0
    extra: dict = field(default_factory=dict)          # nuages des volumes finis, chemins, ... (figures)

    @staticmethod
    def _equilibre(U_eq, poids, L):
        """E[T*], sigma[T*], quantiles de T*, E[u*], sigma[u*] de la loi sum_q w_q delta_{u*_q}."""
        Teq = temperature_moyenne(U_eq)
        E_Teq, sd_Teq = met.moyenne_ecart_type_ponderes(Teq, poids)
        return (float(E_Teq), float(sd_Teq), met.quantiles_moyens_ponderes(Teq, poids, L),
                *met.moyenne_ecart_type_ponderes(U_eq, poids))

    @classmethod
    def depuis_atomes(cls, nom, t, U, U_eq, poids, L=L_QUANTILES, duree=0.0):
        """Loi sum_q w_q delta_{u_q} : U (Q, len(t), N), U_eq (Q, N)."""
        T = temperature_moyenne(U)
        (E_T, sd_T), (E_u, sd_u) = met.moyenne_ecart_type_ponderes(T, poids), met.moyenne_ecart_type_ponderes(U, poids)
        return cls(nom, np.asarray(t), E_T, sd_T, met.quantiles_moyens_ponderes(T, poids, L), E_u, sd_u,
                   *cls._equilibre(U_eq, poids, L), duree)

    @classmethod
    def depuis_volumes_finis(cls, nom, nuages, dyn, materiaux, L=L_QUANTILES, duree=0.0):
        """Loi des cellules à chaque t_k (masses agrégées sur les matériaux, valeur au centre comme main_liouville.py) ;
        T* par la carte d'équilibre z*(nu_q) (p. 3), comme pour les caractéristiques de la même dynamique."""
        U = dyn.decoder(nuages.centres.reshape(-1, nuages.centres.shape[-1]))           # (n1 n2, N)
        T = temperature_moyenne(U)
        nt = len(nuages.t)
        E_T, sd_T, Q_T = np.empty(nt), np.empty(nt), np.empty((L, nt))
        E_u, sd_u = np.empty((nt, U.shape[-1])), np.empty((nt, U.shape[-1]))
        for k in range(nt):
            m = nuages.masses[k].ravel()
            E_T[k], sd_T[k] = met.moyenne_ecart_type_ponderes(T, m)
            E_u[k], sd_u[k] = met.moyenne_ecart_type_ponderes(U, m)
            Q_T[:, k] = met.quantiles_moyens_ponderes(T, m, L)
        return cls(nom, nuages.t, E_T, sd_T, Q_T, E_u, sd_u,
                   *cls._equilibre(dyn.equilibres(materiaux.nus), materiaux.poids, L), duree, {"nuages": nuages})


class ErreursReference:
    """Erreurs d'une propagation contre le Monte Carlo de référence : resultats/reference_{cas}.npz (main_reference.py,
    2^20 tirages du modèle complet, mêmes instants et mêmes noeuds, fonctions quantiles sur L = 2^14 blocs).

    - E[T(t)], sigma[T(t)] : Linf et L2 en t ; E[u], sigma[u] : Linf et L2 en (x, t) (absolues et relatives) ;
    - lois de T(t), t > 0 (T(0) est déterministe) : W1/sigma, W2/sigma et KS à chaque instant ;
    - T* : écarts de E et de sigma, W1/sigma, W2/sigma, KS.
    """

    def __init__(self, nom, dossier=RESULTATS, N=N):
        f = Path(dossier) / f"reference_{nom}{suffixe_maillage(N)}.npz"
        if not f.exists():
            raise FileNotFoundError(f"{f.name} : lancer d'abord python main_reference.py --cas {nom} --N {N}")
        d = np.load(f)
        self.nom, self.n, self.L = nom, int(d["n_ref"]), int(d["L"])
        self.t, self.x, self.h = d["t"], d["x"], 1 / (len(d["x"]) + 1)
        self.ref = Statistiques("référence", d["t"], d["E_T"], d["sd_T"], d["Q_T"], d["E_u"], d["sd_u"],
                                float(d["E_Teq"]), float(d["sd_Teq"]), d["Q_Teq"], d["E_ueq"], d["sd_ueq"])
        self.ic_E_T = 1.96 * d["sd_T"] / np.sqrt(self.n)                   # IC à 95 % de la référence elle-même
        self.ic_E_Teq = 1.96 * float(d["sd_Teq"]) / np.sqrt(self.n)

    @classmethod
    def contre(cls, s, h):
        """Les mêmes erreurs contre une autre propagation s (par exemple le complet aux mêmes nœuds : écart apparié,
        qui retire l'erreur de quadrature commune)."""
        e = cls.__new__(cls)
        e.nom, e.n, e.L, e.t, e.x, e.h, e.ref = s.nom, None, s.Q_T.shape[0], s.t, None, h, s
        e.ic_E_T, e.ic_E_Teq = np.zeros_like(s.E_T), 0.0
        return e

    def __call__(self, s):
        r, t, h = self.ref, self.t, self.h
        if s.E_T.shape != r.E_T.shape or not np.allclose(s.t, t) or s.Q_T.shape != r.Q_T.shape:
            raise ValueError("instants ou nombre de blocs différents de ceux de la référence")
        k = slice(1, None)
        e = {"E[T(t)]": met.erreurs_statistique(s.E_T, r.E_T, t),
             "sigma[T(t)]": met.erreurs_statistique(s.sd_T, r.sd_T, t),
             "E[u](x, t)": met.erreurs_statistique(s.E_u, r.E_u, t, h),
             "sigma[u](x, t)": met.erreurs_statistique(s.sd_u, r.sd_u, t, h),
             "W1/sigma T(t)": met.wasserstein_quantiles(s.Q_T[:, k], r.Q_T[:, k], 1) / r.sd_T[k],
             "W2/sigma T(t)": met.wasserstein_quantiles(s.Q_T[:, k], r.Q_T[:, k], 2) / r.sd_T[k],
             "KS T(t)": np.array([met.ks_quantiles(s.Q_T[:, j], r.Q_T[:, j]) for j in range(1, len(t))]),
             "E[T*]": s.E_Teq - r.E_Teq, "sigma[T*]": s.sd_Teq - r.sd_Teq,
             "W1/sigma T*": met.wasserstein_quantiles(s.Q_Teq, r.Q_Teq, 1) / r.sd_Teq,
             "W2/sigma T*": met.wasserstein_quantiles(s.Q_Teq, r.Q_Teq, 2) / r.sd_Teq,
             "KS T*": met.ks_quantiles(s.Q_Teq, r.Q_Teq)}
        e["résumé"] = {"E[T(t)] Linf": e["E[T(t)]"]["Linf"], "E[T(t)] L2": e["E[T(t)]"]["L2"],
                       "sigma[T(t)] Linf rel.": e["sigma[T(t)]"]["Linf rel."],
                       "E[u] L2 rel.": e["E[u](x, t)"]["L2 rel."], "sigma[u] L2 rel.": e["sigma[u](x, t)"]["L2 rel."],
                       "max_t W1/sigma": float(e["W1/sigma T(t)"].max()),
                       "max_t W2/sigma": float(e["W2/sigma T(t)"].max()), "max_t KS": float(e["KS T(t)"].max()),
                       "|E[T*]|": abs(e["E[T*]"]), "sigma[T*] rel.": abs(e["sigma[T*]"]) / r.sd_Teq,
                       "W1/sigma T*": float(e["W1/sigma T*"]), "W2/sigma T*": float(e["W2/sigma T*"]),
                       "KS T*": float(e["KS T*"])}
        return e


# --- Transports -----------------------------------------------------------------------------------------------------

class Caracteristiques:
    """Transport exact (support, p. 3) : l'état initial est fixé, donc mu_{t|q} = delta_{u(t; nu_q)}, et
    mu_inf ≈ sum_q w_q delta_{u*(nu_q)}. Pour tout ModeleParametrique (complet, POD, PINN, dynamique latente)."""

    def __str__(self):
        return "caractéristiques"

    def propager(self, modele, materiaux, t, nom=None):
        debut = time.perf_counter()
        U, U_eq = modele.resoudre(materiaux.nus, t)
        return Statistiques.depuis_atomes(nom or f"{modele}, caractéristiques", t, U, U_eq, materiaux.poids,
                                          duree=time.perf_counter() - debut)


_AVANCER = None


def _avancer_jax():
    """n pas upwind de taille h, compilés une fois par forme de P (jax.lax.fori_loop, nombre de pas dynamique)."""
    global _AVANCER
    from chaleur.solveurs_jax import appareil                          # noqa: F401 (active le float64 de JAX)
    import jax
    import jax.numpy as jnp
    if _AVANCER is None:
        def avancer(P, a1, a2, h, dz1, dz2, seuil, n):
            zero = lambda G, axe, cote: jnp.pad(G, [(0, 0)] + [(cote, 1 - cote) if a == axe else (0, 0) for a in (1, 2)])

            def pas(_, P):
                # Les quatre mises à jour en place de main_liouville.py, dans le même ordre ; une face absente ajoute
                # 0.0 (exact) : une seule boucle fusionnée par XLA, résultat identique au bit près.
                G1 = h * (a1 * jnp.where(a1 > 0, P[:, :-1, :], P[:, 1:, :])) / dz1
                G2 = h * (a2 * jnp.where(a2 > 0, P[:, :, :-1], P[:, :, 1:])) / dz2
                P = (((P - zero(G1, 1, 0)) + zero(G1, 1, 1)) - zero(G2, 2, 0)) + zero(G2, 2, 1)
                return jnp.where(P < seuil, 0.0, P)
            return jax.lax.fori_loop(0, n, pas, P)
        _AVANCER = jax.jit(avancer)
    return _AVANCER, jnp


@dataclass
class Nuages:
    """Densités transportées par VolumesFinis, aux instants t."""
    t: np.ndarray
    bords: tuple                                       # (n1 + 1,), (n2 + 1,)
    centres: np.ndarray                                # (n1, n2, 2)
    dz: tuple
    masses: np.ndarray                                 # (len(t), n1, n2) : sum_q w_q p_q(t) dz1 dz2 par cellule
    masse_nuages: np.ndarray                           # (len(t), Q) : int p_q(t) dz (conservation)
    P: np.ndarray                                      # (Q, n1, n2) au dernier instant (un seul paquet), sinon None
    chemins: np.ndarray                                # (Q, len(t), 2) : trajectoires exactes (boîte, figures)
    dt: float
    pas: int
    min_P: float                                       # min des densités aux instants t (positivité)


class VolumesFinis:
    """Liouville réduite en volumes finis, un nuage par matériau (algorithme de main_liouville.py, mêmes opérations).

    Boîte englobant les trajectoires exactes (marge 15 %), n1 x n2 cellules ; vitesses aux faces intérieures (faces
    du bord fermées : schéma conservatif) ; flux upwind ; pas commun dt = cfl / (max|a1|/dz1 + max|a2|/dz2), dernier
    pas raccourci pour tomber sur chaque t_k ; gaussienne initiale de largeur 2 dz autour de z0. Positif sous CFL,
    d'ordre 1 (diffusion numérique en O(dz)).
    Les matériaux sont traités par paquets : la mémoire reste bornée, et chaque nuage évolue comme s'il était seul
    (même dt pour tous). moteur = "numpy" : la boucle de main_liouville.py ; "jax" : la même boucle compilée par XLA
    (plus rapide ; vérifiée contre numpy dans validation/valid_liouville.py).
    """

    def __init__(self, n1=200, n2=80, cfl=0.9, marge=0.15, largeur=2, seuil=1e-200, moteur="numpy", paquet=256):
        if moteur not in ("numpy", "jax"):
            raise ValueError(f"moteur inconnu : {moteur} (numpy ou jax)")
        self.n1, self.n2, self.cfl, self.marge, self.largeur, self.seuil = n1, n2, cfl, marge, largeur, seuil
        self.moteur, self.paquet = moteur, paquet

    def __str__(self):
        return f"volumes finis {self.n1} x {self.n2}"

    @staticmethod
    def programme(t, dt):
        """Pas de chaque intervalle [t_(k-1), t_k] de la boucle de main_liouville.py (while s < t_k :
        h = min(dt, t_k - s) ; s += h), regroupés en [h, nombre de pas] (même arithmétique flottante)."""
        groupes, s = [], 0.0
        for tk in t[1:]:
            g = []
            while s < tk:
                h = min(dt, tk - s)
                if g and g[-1][0] == h:
                    g[-1][1] += 1
                else:
                    g.append([h, 1])
                s += h
            groupes.append(g)
        return groupes

    def _evoluer_numpy(self, P, a1, a2, dz1, dz2, groupes):
        """Densités P (Q, n1, n2) à chaque t_k : la boucle de main_liouville.py, en place."""
        yield P
        for g in groupes:
            for h, n in g:
                for _ in range(n):
                    F1 = a1 * np.where(a1 > 0, P[:, :-1, :], P[:, 1:, :])
                    F2 = a2 * np.where(a2 > 0, P[:, :, :-1], P[:, :, 1:])
                    P[:, :-1, :] -= h * F1 / dz1
                    P[:, 1:, :] += h * F1 / dz1
                    P[:, :, :-1] -= h * F2 / dz2
                    P[:, :, 1:] += h * F2 / dz2
                    P[P < self.seuil] = 0.0
            yield P

    def _evoluer_jax(self, P, a1, a2, dz1, dz2, groupes):
        """Même boucle, compilée (jax.lax.fori_loop) ; mêmes opérations dans le même ordre."""
        avancer, jnp = _avancer_jax()
        P, a1, a2 = jnp.asarray(P), jnp.asarray(a1), jnp.asarray(a2)
        dz1, dz2, seuil = jnp.asarray(dz1), jnp.asarray(dz2), jnp.asarray(self.seuil)
        yield np.asarray(P)
        for g in groupes:
            for h, n in g:
                P = avancer(P, a1, a2, jnp.asarray(h), dz1, dz2, seuil, n)
            yield np.asarray(P)

    def transporter(self, dyn, materiaux, t, chemins=None):
        t, nus, w = np.asarray(t, dtype=float), materiaux.nus, materiaux.poids
        if np.size(dyn.z0) != 2:
            raise ValueError("volumes finis dans un plan latent : d_u = 2")
        if chemins is None:
            chemins = dyn.trajectoires_latentes(nus, t)
        n1, n2 = self.n1, self.n2
        bas, haut = chemins.min(axis=(0, 1)), chemins.max(axis=(0, 1))
        bas, haut = bas - self.marge * (haut - bas), haut + self.marge * (haut - bas)
        bords1, bords2 = np.linspace(bas[0], haut[0], n1 + 1), np.linspace(bas[1], haut[1], n2 + 1)
        c1, c2 = (bords1[1:] + bords1[:-1]) / 2, (bords2[1:] + bords2[:-1]) / 2
        dz1, dz2 = bords1[1] - bords1[0], bords2[1] - bords2[0]
        faces1 = np.stack(np.meshgrid(bords1, c2, indexing="ij"), axis=-1)
        faces2 = np.stack(np.meshgrid(c1, bords2, indexing="ij"), axis=-1)
        vitesses = lambda lot: (dyn.vitesse(faces1, lot)[..., 0][:, 1:-1], dyn.vitesse(faces2, lot)[..., 1][:, :, 1:-1])
        paquets = [slice(i, i + self.paquet) for i in range(0, len(nus), self.paquet)]
        m1 = m2 = 0.0
        for sl in paquets:                                                  # pas commun : max sur tous les matériaux
            a1, a2 = vitesses(nus[sl])
            m1, m2 = max(m1, np.abs(a1).max()), max(m2, np.abs(a2).max())
        dt = self.cfl / (m1 / dz1 + m2 / dz2)
        groupes = self.programme(t, dt)
        Z1, Z2 = np.meshgrid(c1, c2, indexing="ij")
        z0 = dyn.z0
        p0 = np.exp(-0.5 * (((Z1 - z0[0]) / (self.largeur * dz1))**2 + ((Z2 - z0[1]) / (self.largeur * dz2))**2))
        p0 /= p0.sum() * dz1 * dz2

        masses, masse_nuages, min_P = np.zeros((len(t), n1, n2)), np.empty((len(t), len(nus))), np.inf
        evoluer = self._evoluer_jax if self.moteur == "jax" else self._evoluer_numpy
        for sl in paquets:
            a1, a2 = vitesses(nus[sl]) if len(paquets) > 1 else (a1, a2)
            P0 = np.array([p0] * len(nus[sl]))                              # un nuage par matériau : (Q, n1, n2)
            for k, P in enumerate(evoluer(P0, a1, a2, dz1, dz2, groupes)):
                masses[k] += np.tensordot(w[sl], P, axes=1) * dz1 * dz2
                masse_nuages[k, sl] = P.sum(axis=(1, 2)) * dz1 * dz2
                min_P = min(min_P, P.min())
        return Nuages(t, (bords1, bords2), np.stack([Z1, Z2], axis=-1), (dz1, dz2), masses, masse_nuages,
                      P if len(paquets) == 1 else None, chemins, float(dt), sum(n for g in groupes for _, n in g),
                      float(min_P))

    def propager(self, dyn, materiaux, t, nom=None):
        debut = time.perf_counter()
        nuages = self.transporter(dyn, materiaux, t)
        return Statistiques.depuis_volumes_finis(nom or f"{dyn}, {self}", nuages, dyn, materiaux,
                                                 duree=time.perf_counter() - debut)


class VolumesFinisNuages(VolumesFinis):
    """Volumes finis de VolumesFinis (même schéma upwind, même CFL, même gaussienne initiale de largeur 2 dz), avec des
    statistiques décodées nuage par nuage : la masse de la cellule c du nuage q est décodée par D(c; nu_q), avec le
    matériau du nuage. Indispensable pour un décodeur conditionné (GalerkinVariete) ; pour un décodeur sans matériau,
    on retrouve Statistiques.depuis_volumes_finis (moments à l'arrondi près, quantiles à la résolution de
    l'histogramme : validation/valid_liouville_variete.py).

    boite = "commune" : une boîte pour tous les nuages, celle de main_liouville.py (chemins exacts, marge 15 %), et
                        le pas de temps commun de main_liouville.py ;
            "nuage"   : une boîte par nuage, son chemin exact entouré de la même marge absolue que la boîte commune
                        (15 % de l'étendue de tous les chemins), donc des pas dz propres, jamais plus grands que ceux
                        de la boîte commune, et un pas de temps propre (CFL du nuage) : les nuages sont des problèmes
                        indépendants (support, p. 3). Un pas commun, fixé par le nuage le plus contraint, ferait
                        tourner les autres à petit nombre de Courant, donc plus diffusifs. Une marge relative au seul
                        chemin du nuage ne suffit pas : l'upwind étale le nuage d'environ sqrt(cellules parcourues)
                        cellules, qui atteindrait le bord ; avec la marge commune, la paroi est au moins aussi loin
                        du chemin que dans la boîte commune, et l'étalement absolu plus petit.
    Diagnostic : bord_nuages (Q, nt), la part de la masse de chaque nuage dans l'anneau de cellules du bord (bords
    fermés : une masse qui y arrive s'y accumule ; la boîte est alors trop petite) ; masse_bord, son maximum, et
    masse_bord_ponderee, le maximum en t de sum_q w_q x part, ce qui pèse sur les statistiques.
    Deux passes par paquets de nuages : (1) vitesses aux faces (gardées) et T aux centres des cellules (plage de
    l'histogramme) ; (2) transport et accumulation à chaque t_k : moments de T et de u, histogramme de T (masse et
    moyenne de T par classe) pour les fonctions quantiles, et dans le plan latent les distances de chaque nuage au
    Dirac exact z_q(t) de la même dynamique, exactes contre un Dirac (pas de transport optimal) :
        W1 = int |c - z_q| dm,   W2^2 = int |c - z_q|^2 dm = |moyenne - z_q|^2 + tr Cov   (dérive, puis étalement).
    L'upwind est d'ordre 1 sur les moments mais 1/2 en distance de Wasserstein (Delarue & Lagoutière, 2011).
    """

    def __init__(self, n1=200, n2=80, cfl=0.9, marge=0.15, largeur=2, seuil=1e-200, moteur="jax", boite="commune",
                 memoire=2**27, classes=2**17):
        super().__init__(n1, n2, cfl, marge, largeur, seuil, moteur, paquet=None)
        if boite not in ("commune", "nuage"):
            raise ValueError(f"boîte inconnue : {boite} (commune ou nuage)")
        self.boite, self.memoire, self.classes = boite, memoire, classes

    def __str__(self):
        return f"volumes finis {self.n1} x {self.n2}, boîte {'commune' if self.boite == 'commune' else 'par nuage'}"

    @staticmethod
    def decoder(dyn, Z, nus):
        """D(z; nu_q) en des points propres à chaque nuage, Z (Q, ..., 2) : avec le matériau si le décodeur en dépend."""
        return dyn.decoder(Z, nus) if dyn.conditionne else dyn.decoder(Z)

    def boites(self, chemins):
        """Coins (Q, 2) bas et haut des boîtes : commune (englobant tous les chemins) ou une par nuage."""
        bas, haut = chemins.min(axis=(0, 1)), chemins.max(axis=(0, 1))
        marge = self.marge * (haut - bas)                                       # marge absolue de la boîte commune
        if self.boite == "commune":
            return np.tile(bas - marge, (len(chemins), 1)), np.tile(haut + marge, (len(chemins), 1))
        return chemins.min(axis=1) - marge, chemins.max(axis=1) + marge

    def transporter(self, dyn, materiaux, t, chemins=None, equilibres=None, nom=None, L=L_QUANTILES):
        """Transport des nuages et statistiques (Statistiques ; extra : distances latentes, masses, positivité, pas)."""
        debut = time.perf_counter()
        t, nus, w = np.asarray(t, dtype=float), materiaux.nus, materiaux.poids
        Q, n1, n2, nt = len(nus), self.n1, self.n2, len(t)
        if np.size(dyn.z0) != 2:
            raise ValueError("volumes finis dans un plan latent : d_u = 2")
        if chemins is None:
            chemins = dyn.trajectoires_latentes(nus, t)
        bas, haut = self.boites(chemins)
        bords1, bords2 = np.linspace(bas[:, 0], haut[:, 0], n1 + 1, axis=1), np.linspace(bas[:, 1], haut[:, 1], n2 + 1, axis=1)
        c1, c2 = (bords1[:, 1:] + bords1[:, :-1]) / 2, (bords2[:, 1:] + bords2[:, :-1]) / 2
        dz1, dz2 = bords1[:, 1] - bords1[:, 0], bords2[:, 1] - bords2[:, 0]                  # (Q,)
        grille = lambda a, b: np.stack(np.broadcast_arrays(a[:, :, None], b[:, None, :]), axis=-1)
        centres = grille(c1, c2)                                                             # (Q, n1, n2, 2)
        dim = np.size(self.decoder(dyn, np.asarray(dyn.z0, dtype=float)[None, None], nus[:1]))
        B = int(max(1, min(Q, self.memoire // (2 * 8 * n1 * n2 * dim))))                     # D et D^2 d'un paquet
        paquets = [slice(i, min(i + B, Q)) for i in range(0, Q, B)]
        commune = self.boite == "commune"

        # 1. Vitesses aux faces intérieures (gardées) et T aux centres (plage de l'histogramme)
        vitesses, T_cell = [], np.empty((Q, n1 * n2))
        for sl in paquets:
            if commune:
                f1, f2 = grille(bords1[:1, 1:-1], c2[:1])[0], grille(c1[:1], bords2[:1, 1:-1])[0]
                a1, a2 = dyn.vitesse(f1, nus[sl])[..., 0], dyn.vitesse(f2, nus[sl])[..., 1]
            else:
                f1, f2 = grille(bords1[sl, 1:-1], c2[sl]), grille(c1[sl], bords2[sl, 1:-1])
                a1, a2 = dyn.vitesse_materiaux(f1, nus[sl])[..., 0], dyn.vitesse_materiaux(f2, nus[sl])[..., 1]
            vitesses.append((a1, a2))
            T_cell[sl] = temperature_moyenne(self.decoder(dyn, centres[sl].reshape(sl.stop - sl.start, -1, 2), nus[sl]))
        m1 = np.concatenate([np.abs(a1).max(axis=(1, 2)) for a1, _ in vitesses])
        m2 = np.concatenate([np.abs(a2).max(axis=(1, 2)) for _, a2 in vitesses])
        if commune:                                                                          # comme VolumesFinis
            dts = np.full(Q, self.cfl / (m1.max() / dz1[0] + m2.max() / dz2[0]))
        else:                                                                                # CFL de chaque nuage
            dts = self.cfl / (m1 / dz1 + m2 / dz2)
        programmes = {dt: self.programme(t, dt) for dt in np.unique(dts)}
        pas = np.array([sum(n for g in programmes[dt] for _, n in g) for dt in dts])
        bas_T, haut_T = T_cell.min(), T_cell.max()
        nb = self.classes
        largeur_T = (haut_T - bas_T) / nb if haut_T > bas_T else 1.0

        # 2. Transport par paquets et accumulation à chaque t_k
        S0, S1T, S2T = np.zeros(nt), np.zeros(nt), np.zeros(nt)
        S1u, S2u = np.zeros((nt, dim)), np.zeros((nt, dim))
        H, HT = np.zeros((nt, nb)), np.zeros((nt, nb))
        W1, W2, derive = np.empty((Q, nt)), np.empty((Q, nt)), np.empty((Q, nt))
        masse_nuages, min_P, bord_q = np.empty((nt, Q)), np.inf, np.empty((Q, nt))
        evoluer = self._evoluer_jax if self.moteur == "jax" else self._evoluer_numpy
        z0 = np.asarray(dyn.z0, dtype=float)
        bord = np.ones((n1, n2), dtype=bool)
        bord[1:-1, 1:-1] = False
        for sl, (a1, a2) in zip(paquets, vitesses):
            b = sl.stop - sl.start
            C = centres[sl].reshape(b, -1, 2)
            D = self.decoder(dyn, C, nus[sl]).reshape(b, n1 * n2, dim)
            D2 = D**2
            T = T_cell[sl]
            classe = np.minimum(((T - bas_T) / largeur_T).astype(int), nb - 1)
            d1, d2 = (dz1[0], dz2[0]) if commune else (dz1[sl, None, None], dz2[sl, None, None])
            Z1, Z2 = centres[sl, ..., 0], centres[sl, ..., 1]
            p0 = np.exp(-0.5 * (((Z1 - z0[0]) / (self.largeur * d1))**2 + ((Z2 - z0[1]) / (self.largeur * d2))**2))
            p0 /= p0.sum(axis=(1, 2), keepdims=True) * d1 * d2
            aire = (d1 * d2) if commune else (dz1[sl] * dz2[sl])[:, None, None]

            def accumuler(k, P, j):
                """Densités P des nuages j (indices dans le paquet) à l'instant t_k."""
                nonlocal min_P
                q = np.arange(sl.start, sl.stop)[j]
                m = (P * (aire if commune else aire[j])).reshape(len(q), -1)               # masse de chaque cellule
                Wr = (w[q, None] * m).ravel()
                Tj = T[j].ravel()
                S0[k] += Wr.sum()
                S1T[k] += Wr @ Tj
                S2T[k] += Wr @ Tj**2
                S1u[k] += Wr @ D[j].reshape(-1, dim)
                S2u[k] += Wr @ D2[j].reshape(-1, dim)
                H[k] += np.bincount(classe[j].ravel(), Wr, nb)
                HT[k] += np.bincount(classe[j].ravel(), Wr * Tj, nb)
                mq = m.sum(axis=1)
                masse_nuages[k, q] = mq
                min_P = min(min_P, float(P.min()))
                bord_q[q, k] = m[:, bord.ravel()].sum(axis=1) / mq
                ecart = C[j] - chemins[q, k][:, None, :]
                r2 = np.einsum("qci,qci->qc", ecart, ecart)
                mn = m / mq[:, None]
                W1[q, k] = np.einsum("qc,qc->q", mn, np.sqrt(r2))
                W2[q, k] = np.sqrt(np.einsum("qc,qc->q", mn, r2))
                derive[q, k] = np.linalg.norm(np.einsum("qc,qci->qi", mn, ecart), axis=-1)

            if commune:                                                                      # un transport par paquet
                for k, P in enumerate(evoluer(p0, a1, a2, d1, d2, programmes[dts[sl.start]])):
                    accumuler(k, P, slice(None))
            else:                                                                            # un transport par nuage
                for j in range(b):
                    un = slice(j, j + 1)
                    for k, P in enumerate(evoluer(p0[un], a1[un], a2[un], d1[un], d2[un], programmes[dts[sl.start + j]])):
                        accumuler(k, P, un)
        E_T = S1T / S0
        sd_T = np.sqrt(np.maximum(S2T / S0 - E_T**2, 0.0))
        E_u = S1u / S0[:, None]
        sd_u = np.sqrt(np.maximum(S2u / S0[:, None] - E_u**2, 0.0))
        Q_T = np.empty((L, nt))
        for k in range(nt):
            pleines = H[k] > 0
            Q_T[:, k] = met.quantiles_moyens_ponderes(HT[k, pleines] / H[k, pleines], H[k, pleines], L)
        if equilibres is None:
            equilibres = dyn.equilibres_latents(nus)
        U_eq = self.decoder(dyn, np.asarray(equilibres)[:, None, :], nus)[:, 0]
        extra = dict(latent=dict(W1=W1, W2=W2, derive=derive), masse_totale=S0, masse_nuages=masse_nuages,
                     min_P=min_P, masse_bord=float(bord_q.max()), masse_bord_ponderee=float((w @ bord_q).max()),
                     bord_nuages=bord_q, dt=float(dts.min()), dts=dts, pas=int(pas.max()), pas_nuages=pas,
                     boites=(bas, haut), dz=(dz1, dz2), plage_T=(bas_T, haut_T), classes=nb, paquet=B, chemins=chemins)
        return Statistiques(nom or f"{dyn}, {self}", t, E_T, sd_T, Q_T, E_u, sd_u,
                            *Statistiques._equilibre(U_eq, w, L), time.perf_counter() - debut, extra)

    def propager(self, dyn, materiaux, t, nom=None):
        return self.transporter(dyn, materiaux, t, nom=nom)
