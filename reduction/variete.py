"""Encodeur-décodeur non linéaire conditionné par le matériau, puis Galerkin sur la variété (partie 2, suite).

    encodeur  : z = E(u) = V^T (u - ubar)                          la POD de ModelePOD : même plan latent, même z0
    décodeur  : D(z; nu) = ubar + V z + Vb N_theta(z, p(nu))         Vb : les autres modes POD (complément orthogonal)
    dynamique : dz/dt = g(z, nu) = J^+ f_nu(D(z; nu))               Galerkin sur la variété (Lee & Carlberg, 2020)
                J = d_z D = V + Vb d_z N,   J^+ = (J^T J)^-1 J^T,   f_nu(u) = A(nu) u + b(nu)

Pourquoi conditionner par nu : à d_u = 2, un autoencodeur non conditionné, linéaire ou non, ne fait pas mieux que la POD,
car u dépend de quatre paramètres (t, nu_1, nu_2, nu_3). Le matériau est connu pour chaque nuage de la Liouville (ce sont
les nœuds nu_q) : z n'a plus à porter que l'évolution à matériau fixé (docs/reduction_non_lineaire.md, §1).

Propriétés par construction :
- E(D(z; nu)) = z pour tout nu (V^T Vb = 0) : plan latent et état initial z0 = E(u0) communs à tous les matériaux ;
- J^T J = I + d_zN^T d_zN >= I : D est une immersion, la Galerkin est définie partout ;
- N = 0 redonne la POD : la dernière couche est nulle à l'initialisation, l'apprentissage part de la POD.

Galerkin : A(nu) est symétrique définie négative, donc f_nu = -grad Psi_nu avec
Psi_nu(u) = 1/2 <u, -A u>_h - <b, u>_h = 1/2 |u - u*|_E^2 + cste. Alors dz/dt = -G^-1 grad_z(Psi_nu o D), avec
G = h J^T J la métrique induite par <., .>_h :
flot de gradient (Psi_nu(D(z(t))) décroît), et l'équilibre latent est un point critique de |D(z; nu) - u*|_E : la
meilleure approximation de u* sur la variété s'il en est le minimum global (Céa sur la variété ; vérifié).
Borne a posteriori, avec e = u - D(z(t)) et le résidu r = (I - J J^+) f_nu(D(z)) :
    |e(t)|_h^2 + int_0^t |e|_E^2 <= |e(0)|_h^2 + int_0^t |r|_E*^2,   |v|_E^2 = <v, -A v>_h,   |r|_E*^2 = <r, (-A)^-1 r>_h

Perte (variante "complete") : cette borne évaluée sur la solution projetée z = E(u), plus l'erreur de projection,
    L = E_nu[ int_0^1 (|u - D(E u)|_E^2 + |(I - Pi) f(D(E u))|_E*^2) dt + |u* - D(E u*)|_E^2 + |u0 - D(z0)|_h^2 ],
tous les poids à 1 (unités de la borne). Variantes : "energie" (sans le résidu) et "l2" (projection en norme L2, sans
résidu : la perte de Lee & Carlberg). Données : trajectoires exactes du modèle complet aux instants t = s^2.
"""
import functools
import pickle
import time
from dataclasses import asdict, dataclass

import numpy as np
import scipy.sparse as sp
from scipy.integrate import solve_ivp

from chaleur.solveurs_jax import appareil                              # active le float64 de JAX : en premier
import jax
import jax.numpy as jnp
import optax

from chaleur.cas import CAS, M, temperature_moyenne
from reduction.liouville import DynamiqueLatente
from reduction.pinn import init_reseau, loi_jax

PERTES = ("l2", "energie", "complete")


# --- Modèle complet : opérateurs affines et trajectoires exactes ------------------------------------------------------

def decomposition_affine(pb):
    """A(nu) = A0 + sum_m nu_m A_m et b(nu) = b0 + sum_m nu_m b_m, en matrices denses (exact : A et b sont affines en
    nu dans les deux cas, comme dans ModelePOD). Renvoie A0 (N, N), Am (M, N, N), b0 (N,), bm (M, N)."""
    A0, b0 = pb.operateur(np.zeros(M))
    A0 = A0.toarray()
    Am, bm = [], []
    for m in range(M):
        A, b = pb.operateur(np.eye(M)[m])
        Am.append(A.toarray() - A0)
        bm.append(b - b0)
    return A0, np.array(Am), b0, np.array(bm)


def operateurs(affine, nus):
    """A(nu_i) (n, N, N) et b(nu_i) (n, N)."""
    A0, Am, b0, bm = affine
    nus = np.atleast_2d(np.asarray(nus, dtype=float))
    return A0 + np.einsum("nm,mij->nij", nus, Am), b0 + nus @ bm


def decomposition_tridiagonale(pb):
    """Même décomposition affine que decomposition_affine, A stockée par ses trois diagonales (différences finies à
    trois points) : lignes (A_{i,i-1}, A_{i,i}, A_{i,i+1}), A_{0,-1} = A_{N-1,N} = 0. A0 (3, N), Am (M, 3, N)."""
    def diagonales(A):
        A = sp.csr_matrix(A)
        D = np.array([np.r_[0.0, A.diagonal(-1)], A.diagonal(0), np.r_[A.diagonal(1), 0.0]])
        reste = A - sp.diags([D[0, 1:], D[1], D[2, :-1]], [-1, 0, 1])
        assert abs(reste).max() == 0, "opérateur non tridiagonal"
        return D
    A0, b0 = pb.operateur(np.zeros(M))
    D0 = diagonales(A0)
    Dm, bm = [], []
    for m in range(M):
        A, b = pb.operateur(np.eye(M)[m])
        Dm.append(diagonales(A) - D0)
        bm.append(b - b0)
    return D0, np.array(Dm), b0, np.array(bm)


def operateurs_tridiagonaux(affine3, nus):
    """Diagonales de A(nu_i) (n, 3, N) et b(nu_i) (n, N)."""
    D0, Dm, b0, bm = affine3
    nus = np.atleast_2d(np.asarray(nus, dtype=float))
    return D0 + np.einsum("nm,mij->nij", nus, Dm), b0 + nus @ bm


def produit_A(A, d):
    """A d, A dense (N, N) ou par ses trois diagonales (3, N) (decomposition_tridiagonale) : O(N) au lieu de O(N^2)."""
    if A.shape == (3, d.shape[-1]) and d.shape[-1] != 3:
        zero = jnp.zeros(1, d.dtype)
        return A[0] * jnp.concatenate([zero, d[:-1]]) + A[1] * d + A[2] * jnp.concatenate([d[1:], zero])
    return A @ d


def trajectoires_exactes(pb, nus, t, affine=None):
    """Trajectoires u(t; nu_i) (n, len(t), N) et équilibres u*(nu_i) (n, N) du modèle semi-discret, exactes en temps :
    A(nu) est symétrique, A = Q diag(lam) Q^T, et u(t) = u* + Q exp(lam t) Q^T (u0 - u*), à tout instant t."""
    A, b = operateurs(decomposition_affine(pb) if affine is None else affine, nus)
    lam, Q = np.linalg.eigh(A)
    us = np.linalg.solve(A, -b[..., None])[..., 0]
    c = np.einsum("nji,nj->ni", Q, pb.u0 - us)
    t = np.asarray(t, dtype=float)
    return us[:, None, :] + np.einsum("nij,ntj->nti", Q, np.exp(lam[:, None, :] * t[None, :, None]) * c[:, None, :]), us


# --- Encodeur-décodeur ---------------------------------------------------------------------------------------------

class VarieteConditionnee:
    """Encodeur z = V^T (u - ubar) et décodeur D(z; nu) = ubar + V z + Vb N_theta(z, p(nu)).

    N_theta : perceptron tanh (Glorot ; dernière couche nulle : la POD au départ), entrées z centré-réduit et
    p = (phi(nu) - E phi) / sd phi (normalisation du PINN), sorties multipliées par l'écart-type de chaque coefficient
    q_j = Vb_j^T (u - ubar) des clichés d'apprentissage. Les paramètres appris sont dans self.theta.
    """

    def __init__(self, nom, ubar, V, Vb, normalisation, largeur=64, profondeur=3):
        self.nom = nom
        self.ubar, self.V, self.Vb = (jnp.asarray(a, jnp.float64) for a in (ubar, V, Vb))
        self.d_u, self.r = self.V.shape[1], self.Vb.shape[1]
        self.mz, self.sz, self.sq = (jnp.asarray(a, jnp.float64) for a in normalisation)
        self.tailles = [self.d_u + M] + [largeur] * profondeur + [self.r]
        self.normaliser = loi_jax(CAS[nom])[1]
        self.theta = None
        self._decoder_lot = jax.jit(jax.vmap(jax.vmap(self.decoder_point, (None, 0, None)), (None, 0, 0)))

    @classmethod
    def depuis_pod(cls, pod, nom, X, d_u=2, modes=0, largeur=64, profondeur=3):
        """Plan latent : les d_u premiers modes de `pod` ; correction sur les `modes` suivants (0 : tout le complément).
        Normalisation des entrées z et des sorties q sur les clichés d'apprentissage X (..., N)."""
        r = pod.modes.shape[1] - d_u if modes == 0 else modes
        V, Vb = pod.modes[:, :d_u], pod.modes[:, d_u:d_u + r]
        Xc = np.asarray(X, dtype=float).reshape(-1, len(pod.ubar)) - pod.ubar
        z, q = Xc @ V, Xc @ Vb
        return cls(nom, pod.ubar, V, Vb, (z.mean(axis=0), z.std(axis=0), q.std(axis=0)), largeur, profondeur)

    def init(self, cle):
        """Paramètres initiaux : Glorot, dernière couche nulle (N = 0 : exactement la POD)."""
        theta = init_reseau(cle, self.tailles, jnp.float64)
        W, b = theta[-1]
        theta[-1] = (jnp.zeros_like(W), jnp.zeros_like(b))
        return theta

    # --- en un point (JAX) -----------------------------------------------------------------------------------------

    def correction(self, theta, z, p):
        x = jnp.concatenate([(z - self.mz) / self.sz, p])
        for W, b in theta[:-1]:
            x = jnp.tanh(x @ W + b)
        W, b = theta[-1]
        return (x @ W + b) * self.sq

    def decoder_point(self, theta, z, p):
        return self.ubar + self.V @ z + self.Vb @ self.correction(theta, z, p)

    def jacobienne_point(self, theta, z, p):
        """J = d_z D (N, d_u), par différentiation automatique en mode direct (d_u directions)."""
        return jax.jacfwd(self.decoder_point, argnums=1)(theta, z, p)

    def galerkin_point(self, theta, z, p, A, b):
        """Vitesse latente g = J^+ f(D) (projection orthogonale de f sur le plan tangent) et résidu r = f(D) - J g."""
        d = self.decoder_point(theta, z, p)
        J = self.jacobienne_point(theta, z, p)
        f = produit_A(A, d) + b                                     # A dense (N, N) ou trois diagonales (3, N)
        g = jnp.linalg.solve(J.T @ J, J.T @ f)
        return g, f - J @ g

    def champ_point(self, theta, z, p, A, b):
        return self.galerkin_point(theta, z, p, A, b)[0]

    def bruts(self, theta, X, A, B, b, p, h, residu):
        """Quantités de la perte pour les clichés X (T, N) d'un matériau (A, B = (-A)^-1, b, p) : |e|_E^2, |e|_h^2,
        |r|_E*^2 (nul si residu est faux) et l'écart de température moyenne T(u) - T(D(E u)), e = u - D(E u)."""
        Z = (X - self.ubar) @ self.V
        D = jax.vmap(self.decoder_point, (None, 0, None))(theta, Z, p)
        E = X - D
        eE = h * jnp.einsum("ti,ij,tj->t", E, -A, E)
        eL = h * jnp.sum(E**2, axis=-1)
        if residu:
            J = jax.vmap(self.jacobienne_point, (None, 0, None))(theta, Z, p)            # (T, N, d_u)
            F = D @ A.T + b
            G = jnp.einsum("tni,tnj->tij", J, J)
            c = jnp.linalg.solve(G, jnp.einsum("tni,tn->ti", J, F)[..., None])[..., 0]
            R = F - jnp.einsum("tni,ti->tn", J, c)
            rE = h * jnp.einsum("ti,ij,tj->t", R, B, R)
        else:
            rE = jnp.zeros_like(eE)
        return eE, eL, rE, temperature_moyenne(E)

    # --- en lot (numpy) --------------------------------------------------------------------------------------------

    def encoder(self, u):
        return (np.asarray(u, dtype=float) - np.asarray(self.ubar)) @ np.asarray(self.V)

    def decoder(self, z, nus, theta=None, paquet=64):
        """D(z; nu_q) en des points propres à chaque matériau : z (Q, ..., d_u), nus (Q, M) -> (Q, ..., N)."""
        theta = self.theta if theta is None else theta
        nus = np.atleast_2d(np.asarray(nus, dtype=float))
        z = np.asarray(z, dtype=float)
        if z.shape[0] != len(nus) or z.shape[-1] != self.d_u:
            raise ValueError(f"z {z.shape} : attendu (Q = {len(nus)}, ..., {self.d_u})")
        Z = jnp.asarray(z.reshape(len(nus), -1, self.d_u))
        p = self.normaliser(jnp.asarray(nus))
        D = [np.asarray(self._decoder_lot(theta, Z[i:i + paquet], p[i:i + paquet])) for i in range(0, len(nus), paquet)]
        return np.concatenate(D).reshape(*z.shape[:-1], -1)


# --- Données et perte ----------------------------------------------------------------------------------------------

class Donnees:
    """Clichés exacts de n matériaux : trajectoires aux instants t_j = (j / n_temps)^2 (serrés dans la couche initiale)
    et équilibre au dernier indice, X (n, n_temps + 2, N) ; opérateurs A, b, B = (-A)^-1 ; matériaux normalisés p."""

    def __init__(self, pb, nus, n_temps, normaliser, affine=None):
        self.pb, self.h = pb, float(pb.h)
        self.nus = np.atleast_2d(np.asarray(nus, dtype=float))
        s = np.arange(n_temps + 1) / n_temps
        self.t = s**2
        w = 2 * s / n_temps                                    # trapèzes en s : int_0^1 . dt = int_0^1 . 2 s ds
        w[[0, -1]] *= 0.5
        self.w_t = w                                           # somme 1
        affine = decomposition_affine(pb) if affine is None else affine
        U, U_eq = trajectoires_exactes(pb, self.nus, self.t, affine)
        self.X = np.concatenate([U, U_eq[:, None]], axis=1)
        self.A, self.b = operateurs(affine, self.nus)
        self.B = np.linalg.inv(-self.A)
        self.p = np.asarray(normaliser(jnp.asarray(self.nus)))
        self.norme2 = self.h * np.sum(self.X**2, axis=-1)      # |u|_h^2 de chaque cliché (erreurs relatives)

    def __len__(self):
        return len(self.nus)

    def poids(self, perte):
        """Poids (wE, wL, wR) de |e|_E^2, |e|_h^2 et |r|_E*^2 pour chaque cliché, (n, n_temps + 2) chacun : la perte
        est sum wE |e|_E^2 + wL |e|_h^2 + wR |r|_E*^2 (moyenne sur les matériaux, intégrale en temps)."""
        if perte not in PERTES:
            raise ValueError(f"perte inconnue : {perte} ({', '.join(PERTES)})")
        n, nt1 = self.X.shape[:2]
        nt = nt1 - 1                                           # instants de la trajectoire ; indice nt : équilibre
        wE, wL, wR = (np.zeros((n, nt1)) for _ in range(3))
        traj = np.broadcast_to(self.w_t, (n, nt))
        if perte == "l2":
            wL[:, :nt], wL[:, nt] = traj, 1.0
            wL[:, 0] += 1.0                                    # état initial (poids nul dans l'intégrale en temps)
        else:
            wE[:, :nt], wE[:, nt], wL[:, 0] = traj, 1.0, 1.0
            if perte == "complete":
                wR[:, :nt] = traj
        return wE / n, wL / n, wR / n


def bruts_jeu(v, theta, donnees, residu=True, paquet=32):
    """Quantités brutes (|e|_E^2, |e|_h^2, |r|_E*^2, écart de T) de tous les clichés d'un jeu : 4 tableaux (n, nt1)."""
    if not hasattr(v, "_bruts_jeu"):
        v._bruts_jeu = {}
    cle = (residu, donnees.h)
    if cle not in v._bruts_jeu:
        f = functools.partial(v.bruts, h=donnees.h, residu=residu)
        v._bruts_jeu[cle] = jax.jit(jax.vmap(f, (None, 0, 0, 0, 0, 0)))
    morceaux = []
    for i in range(0, len(donnees), paquet):
        sl = slice(i, i + paquet)
        morceaux.append([np.asarray(a) for a in v._bruts_jeu[cle](
            theta, *(jnp.asarray(x[sl]) for x in (donnees.X, donnees.A, donnees.B, donnees.b, donnees.p)))])
    return [np.concatenate([m[k] for m in morceaux]) for k in range(4)]


def perte_jeu(v, theta, donnees, perte):
    """Perte exacte sur tout un jeu (somme pondérée, sans tirage) et ses trois termes (E, L2, résidu)."""
    eE, eL, rE, _ = bruts_jeu(v, theta, donnees, residu=perte == "complete")
    termes = [float(np.sum(w * q)) for w, q in zip(donnees.poids(perte), (eE, eL, rE))]
    return sum(termes), termes


class Lots:
    """Estimateur sans biais de la perte sur des lots de clichés, pour Adam (lot tiré à chaque itération) et L-BFGS
    (lot fixe) : pour chaque matériau du lot, l'état initial, l'équilibre et lot_instants - 2 instants de la
    trajectoire tirés uniformément (avec remise), pondérés pour que l'espérance soit la perte du jeu.

    Les tableaux du jeu (self.tableaux) sont passés en argument aux fonctions compilées, pas capturés comme constantes.
    """

    def __init__(self, v, donnees, perte, lot_instants):
        if perte not in PERTES:
            raise ValueError(f"perte inconnue : {perte} ({', '.join(PERTES)})")
        self.n, self.nt1 = donnees.X.shape[:2]
        self.Bt = lot_instants
        self.tableaux = tuple(jnp.asarray(a) for a in (donnees.X, donnees.A, donnees.B, donnees.b, donnees.p,
                                                       *donnees.poids(perte)))
        self._bruts = jax.vmap(functools.partial(v.bruts, h=donnees.h, residu=perte == "complete"),
                               (None, 0, 0, 0, 0, 0))

    def materiaux(self, cle, taille):
        """Matériaux d'un lot d'Adam : tirés uniformément, avec remise."""
        return jax.random.randint(cle, (taille,), 0, self.n)

    def instants(self, cle, I):
        """Indices J (len(I), lot_instants) des clichés de chaque matériau et facteurs de l'estimateur (1, lot_instants) :
        indice 0 (état initial) et nt1 - 1 (équilibre) toujours, les autres uniformes sur 1 .. nt1 - 2."""
        Jr = jax.random.randint(cle, (len(I), self.Bt - 2), 1, self.nt1 - 1)
        J = jnp.concatenate([jnp.zeros_like(Jr[:, :1]), jnp.full_like(Jr[:, :1], self.nt1 - 1), Jr], axis=1)
        mult = jnp.concatenate([jnp.ones(2), jnp.full(self.Bt - 2, (self.nt1 - 2) / (self.Bt - 2))])
        return J, mult[None, :] * (self.n / len(I))

    def perte(self, theta, I, J, echelle, tableaux):
        """Estimation de la perte sur le lot (I, J) et de ses trois termes (E, L2, résidu)."""
        X, A, B, b, P, *W = tableaux
        Q = self._bruts(theta, X[I[:, None], J], A[I], B[I], b[I], P[I])
        termes = jnp.stack([jnp.sum(W[k][I[:, None], J] * echelle * Q[k]) for k in range(3)])
        return jnp.sum(termes), termes


# --- Entraînement --------------------------------------------------------------------------------------------------

@dataclass
class Config:
    perte: str = "complete"                 # "l2", "energie" ou "complete"
    largeur: int = 64
    profondeur: int = 3                     # couches cachées
    modes: int = 0                          # modes de correction (0 : tout le complément orthogonal, N - d_u)
    n_temps: int = 100                      # instants t_j = (j / n_temps)^2
    n_app: int = 400                        # matériaux d'apprentissage
    adam: int = 20000
    lbfgs: int = 2000
    lot_materiaux: int = 32                 # lot d'Adam : lot_materiaux x lot_instants clichés
    lot_instants: int = 64                  # dont l'état initial et l'équilibre de chaque matériau
    lot_lbfgs: int = 128                    # matériaux du lot fixe de L-BFGS (x lot_instants clichés)
    lr_debut: float = 1e-3
    lr_fin: float = 1e-5
    suivi: int = 100                        # période de l'historique (itérations)
    graine: int = 0


def entrainer(v, app, suivi, cfg, journal=print):
    """Adam (lots tirés à chaque itération) puis L-BFGS (lot fixe) sur la perte cfg.perte (estimateur sans biais :
    Lots) ; renvoie les paramètres de plus petite perte de suivi (matériaux à part, perte exacte) et l'historique."""
    lots = Lots(v, app, cfg.perte, cfg.lot_instants)
    cle = jax.random.PRNGKey(cfg.graine)
    cle, c_init, c_fixe = jax.random.split(cle, 3)
    theta = v.init(c_init)
    n, nt1 = lots.n, lots.nt1

    # Suivi : perte exacte et erreurs sur des matériaux à part (le résidu est toujours mesuré)
    Ws, Wc = suivi.poids(cfg.perte), suivi.poids("complete")

    def mesurer(theta):
        eE, eL, rE, eT = bruts_jeu(v, theta, suivi, residu=True)
        c = [float(np.sum(w * q)) for w, q in zip(Wc, (eE, eL, rE))]
        rel = np.sqrt(eL / suivi.norme2)
        return dict(perte_suivi=float(sum(np.sum(w * q) for w, q in zip(Ws, (eE, eL, rE)))), suivi_E=c[0],
                    suivi_L2=c[1], suivi_residu=c[2], suivi_complete=sum(c), e_rel_moy=float(rel.mean()),
                    e_rel_max=float(rel.max()), e_T_max=float(np.abs(eT).max()))

    pod = mesurer(theta)                                                     # N = 0 : la POD
    total = cfg.adam + cfg.lbfgs
    periode = cfg.suivi * max(1, round(total / 20 / cfg.suivi))
    hist = {k: [] for k in ("iteration", "phase", "lr", "perte", "temps", *pod)}
    hist["pod"] = pod
    meilleur = dict(perte=pod["perte_suivi"], theta=theta, iteration=0)
    debut = time.perf_counter()
    journal(f"  {cfg.perte} : {n} matériaux x {nt1} clichés ; suivi {len(suivi)} matériaux ; POD (N = 0) : perte de "
            f"suivi {pod['perte_suivi']:.3e}, erreur rel. moy. {pod['e_rel_moy']:.1e}, max {pod['e_rel_max']:.1e}")

    def noter(it, phase, lr, perte, theta):
        m = mesurer(theta)
        for k, val in dict(iteration=it, phase=phase, lr=lr, perte=perte, temps=time.perf_counter() - debut, **m).items():
            hist[k].append(val)
        if m["perte_suivi"] < meilleur["perte"]:
            meilleur.update(perte=m["perte_suivi"], theta=theta, iteration=it)
        if it % periode == 0 or it == total:
            journal(f"    {phase:5s} {it:6d}  perte {perte:.3e} | suivi {m['perte_suivi']:.3e} "
                    f"(/ POD {m['perte_suivi'] / pod['perte_suivi']:.1e}) ; résidu {m['suivi_residu']:.1e} ; "
                    f"erreur rel. moy. {m['e_rel_moy']:.1e}, max {m['e_rel_max']:.1e} ; |dT| max {m['e_T_max']:.1e} "
                    f"| {hist['temps'][-1]:.0f} s")

    taux = optax.exponential_decay(cfg.lr_debut, max(cfg.adam, 1), cfg.lr_fin / cfg.lr_debut)
    opt = optax.adam(taux)
    etat = opt.init(theta)

    @jax.jit
    def pas_adam(theta, etat, cle, tableaux):
        c1, c2 = jax.random.split(cle)
        I = lots.materiaux(c1, cfg.lot_materiaux)
        J, echelle = lots.instants(c2, I)
        (perte, _), g = jax.value_and_grad(lots.perte, has_aux=True)(theta, I, J, echelle, tableaux)
        maj, etat = opt.update(g, etat, theta)
        return optax.apply_updates(theta, maj), etat, perte

    for it in range(1, cfg.adam + 1):
        cle, sous = jax.random.split(cle)
        theta, etat, perte = pas_adam(theta, etat, sous, lots.tableaux)
        if it % cfg.suivi == 0 or it == cfg.adam:
            noter(it, "adam", float(taux(it)), float(perte), theta)

    if cfg.lbfgs > 0:                                                        # L-BFGS sur un lot fixe
        c1, c2 = jax.random.split(c_fixe)
        I = jax.random.permutation(c1, n)[:min(cfg.lot_lbfgs, n)]           # sans remise : toujours sans biais
        lot = (I, *lots.instants(c2, I), lots.tableaux)
        opt2 = optax.lbfgs()
        etat2 = opt2.init(theta)

        @jax.jit
        def pas_lbfgs(theta, etat, lot):
            f = lambda th: lots.perte(th, *lot)[0]
            perte, g = optax.value_and_grad_from_state(f)(theta, state=etat)
            maj, etat = opt2.update(g, etat, theta, value=perte, grad=g, value_fn=f)
            return optax.apply_updates(theta, maj), etat, perte

        for it in range(cfg.adam + 1, total + 1):
            nouveaux, etat2, perte = pas_lbfgs(theta, etat2, lot)
            if not np.isfinite(float(perte)):
                journal(f"    L-BFGS arrêté à l'itération {it} : perte non finie")
                break
            theta = nouveaux
            if it % cfg.suivi == 0 or it == total:
                noter(it, "lbfgs", float(optax.tree_utils.tree_get(etat2, "learning_rate")), float(perte), theta)
    hist["meilleure_iteration"] = meilleur["iteration"]
    hist["duree"] = time.perf_counter() - debut
    journal(f"  {cfg.perte} : paramètres retenus à l'itération {meilleur['iteration']} (plus petite perte de suivi, "
            f"{meilleur['perte']:.3e}, soit {meilleur['perte'] / pod['perte_suivi']:.1e} x la POD) ; {hist['duree']:.0f} s")
    return meilleur["theta"], hist


# --- Sauvegarde ----------------------------------------------------------------------------------------------------

def sauver(fichier, v, theta, cfg, hist):
    with open(fichier, "wb") as f:
        pickle.dump({"cas": v.nom, "config": asdict(cfg), "params": [(np.asarray(W), np.asarray(b)) for W, b in theta],
                     "ubar": np.asarray(v.ubar), "V": np.asarray(v.V), "Vb": np.asarray(v.Vb),
                     "normalisation": [np.asarray(a) for a in (v.mz, v.sz, v.sq)], "historique": hist,
                     "jax": jax.__version__, "appareil": appareil()}, f)


def charger(fichier):
    """Variété (paramètres dans .theta), configuration et contenu du fichier écrit par sauver."""
    with open(fichier, "rb") as f:
        d = pickle.load(f)
    cfg = Config(**d["config"])
    v = VarieteConditionnee(d["cas"], d["ubar"], d["V"], d["Vb"], d["normalisation"], cfg.largeur, cfg.profondeur)
    v.theta = [(jnp.asarray(W), jnp.asarray(b)) for W, b in d["params"]]
    return v, cfg, d


# --- Galerkin sur la variété ---------------------------------------------------------------------------------------

class GalerkinVariete(DynamiqueLatente):
    """dz/dt = J^+ f_nu(D(z; nu)) pour chaque matériau, sur la variété conditionnée v (paramètres v.theta).

    Le décodeur dépend de nu : decoder(z, nus). Trajectoires latentes : tous les matériaux dans une seule EDO (BDF,
    jacobienne diagonale par blocs d_u x d_u, par différentiation automatique) ; équilibres : Newton amorti sur
    g(z, nu) = 0 depuis z(t_fin). C'est un ModeleParametrique : Caracteristiques().propager(galerkin, materiaux, t).
    Volumes finis : VolumesFinisNuages (reduction/liouville.py), qui décode chaque nuage avec son matériau
    (Statistiques.depuis_volumes_finis décode les cellules sans le matériau : pas pour ce décodeur).
    """
    conditionne = True                                                              # decoder(z, nus)
    POINTS = 4096                                                                   # paquet de points des vitesses

    def __init__(self, v, nom="", rtol=1e-10, atol=1e-12):
        self.v, self.etiquette, self.rtol, self.atol = v, nom, rtol, atol
        self.pb = CAS[v.nom].probleme(len(v.ubar))                                  # maillage du décodeur
        self.affine3 = decomposition_tridiagonale(self.pb)                          # en ligne : A D en O(N)
        self.z0 = v.encoder(self.pb.u0)
        par_materiau = (None, 0, 0, 0, 0)
        self._g = jax.jit(jax.vmap(v.champ_point, par_materiau))                     # un point par matériau
        self._dg = jax.jit(jax.vmap(jax.jacfwd(v.champ_point, argnums=1), par_materiau))
        points = jax.vmap(v.galerkin_point, (None, 0, None, None, None))
        self._gr_points = jax.jit(jax.vmap(points, par_materiau))                     # points propres (Q, P, d_u)
        self._g_communs = jax.jit(jax.vmap(jax.vmap(v.champ_point, (None, 0, None, None, None)),
                                           (None, None, 0, 0, 0)))                    # points communs (P, d_u)
        self._g_propres = jax.jit(jax.vmap(jax.vmap(v.champ_point, (None, 0, None, None, None)),
                                           (None, 0, 0, 0, 0)))                       # points propres (Q, P, d_u)

    def __str__(self):
        return f"variété conditionnée{f' ({self.etiquette})' if self.etiquette else ''} + Galerkin"

    @functools.cached_property
    def affine(self):
        """Décomposition affine dense (énergie, Céa, borne a posteriori : évaluations hors ligne)."""
        return decomposition_affine(self.pb)

    def materiaux(self, nus):
        """nus (Q, M), p normalisés, A par ses trois diagonales (Q, 3, N) et b (Q, N), en tableaux JAX."""
        nus = np.atleast_2d(np.asarray(nus, dtype=float))
        A, b = operateurs_tridiagonaux(self.affine3, nus)
        return nus, self.v.normaliser(jnp.asarray(nus)), jnp.asarray(A), jnp.asarray(b)

    def decoder(self, z, nus=None):
        if nus is None:
            raise ValueError("décodeur conditionné par le matériau : decoder(z, nus)")
        return self.v.decoder(z, nus)

    def encoder(self, u):
        return self.v.encoder(u)

    def _par_paquets(self, f, Z, axe, axe_sortie):
        """f appliquée par paquets de POINTS points le long de l'axe `axe` de Z (axe `axe_sortie` du résultat ; le
        dernier paquet est complété, pour ne compiler qu'une forme) : la mémoire reste bornée (une vitesse demande D, J
        et f(D) en chaque point)."""
        n, P = Z.shape[axe], self.POINTS
        if n <= P:
            return np.asarray(f(jnp.asarray(Z)))
        morceaux = []
        for i in range(0, n, P):
            m = np.take(Z, np.arange(i, min(i + P, n)), axis=axe)
            if m.shape[axe] < P:                                                   # complété par le dernier point
                m = np.concatenate([m, np.repeat(np.take(m, [-1], axis=axe), P - m.shape[axe], axis=axe)], axis=axe)
            morceaux.append(np.take(np.asarray(f(jnp.asarray(m))), np.arange(min(P, n - i)), axis=axe_sortie))
        return np.concatenate(morceaux, axis=axe_sortie)

    def vitesse(self, z, nus):
        """g(z, nu_q) en des points z (..., d_u) communs à tous les matériaux : (Q, ..., d_u)."""
        nus, p, A, b = self.materiaux(nus)
        z = np.asarray(z, dtype=float)
        G = self._par_paquets(lambda Z: self._g_communs(self.v.theta, Z, p, A, b), z.reshape(-1, self.v.d_u), 0, 1)
        return G.reshape(len(nus), *z.shape)

    def vitesse_materiaux(self, Z, nus):
        """g(z_q, nu_q) en des points propres à chaque matériau, Z (Q, ..., d_u) : (Q, ..., d_u)."""
        nus, p, A, b = self.materiaux(nus)
        Z = np.asarray(Z, dtype=float)
        G = self._par_paquets(lambda W: self._g_propres(self.v.theta, W, p, A, b), Z.reshape(len(nus), -1, self.v.d_u),
                              1, 1)
        return G.reshape(Z.shape)

    def galerkin(self, Z, nus):
        """Vitesses latentes g et résidus r en des points propres à chaque matériau, Z (Q, P, d_u) : (Q, P, d_u), (Q, P, N)."""
        nus, p, A, b = self.materiaux(nus)
        g, r = self._gr_points(self.v.theta, jnp.asarray(Z), p, A, b)
        return np.asarray(g), np.asarray(r)

    def trajectoires_latentes(self, nus, t, rtol=None, atol=None):
        nus, p, A, b = self.materiaux(nus)
        Q, d, th = len(nus), self.v.d_u, self.v.theta
        t = np.asarray(t, dtype=float)
        fun = lambda s, y: np.asarray(self._g(th, jnp.asarray(y.reshape(Q, d)), p, A, b)).ravel()
        blocs = (np.arange(Q), np.arange(Q + 1))

        def jac(s, y):
            dg = np.asarray(self._dg(th, jnp.asarray(y.reshape(Q, d)), p, A, b))
            return sp.bsr_matrix((dg, *blocs), shape=(Q * d, Q * d)).tocsc()

        sol = solve_ivp(fun, (0.0, float(t[-1])), np.tile(self.z0, Q), method="BDF", t_eval=t, jac=jac,
                        rtol=self.rtol if rtol is None else rtol, atol=self.atol if atol is None else atol)
        if not sol.success:
            raise RuntimeError(f"EDO latente : {sol.message}")
        self.evaluations = (sol.nfev, sol.njev)
        return sol.y.T.reshape(len(t), Q, d).swapaxes(0, 1)

    def equilibres_latents(self, nus, z_init=None, tol=1e-12, iterations=60):
        """z*(nu_q), g(z*, nu_q) = 0, par Newton amorti (|g| décroît à chaque pas) depuis z_init (défaut : z(t = 1))."""
        nus, p, A, b = self.materiaux(nus)
        th = self.v.theta
        z = np.array(self.trajectoires_latentes(nus, [0.0, 1.0])[:, -1] if z_init is None else z_init, dtype=float)
        g = lambda z: np.asarray(self._g(th, jnp.asarray(z), p, A, b))
        gz = g(z)
        for _ in range(iterations):
            norme = np.linalg.norm(gz, axis=-1)
            if norme.max() <= tol:
                break
            delta = -np.linalg.solve(np.asarray(self._dg(th, jnp.asarray(z), p, A, b)), gz[..., None])[..., 0]
            pas = np.ones(len(z))
            for _ in range(40):
                zn = z + pas[:, None] * delta
                gn = g(zn)
                ok = (np.linalg.norm(gn, axis=-1) < norme) | (norme <= tol)
                if ok.all():
                    break
                pas = np.where(ok, pas, pas / 2)
            z, gz = zn, gn
        self.residu_equilibre = float(np.linalg.norm(gz, axis=-1).max())
        if self.residu_equilibre > tol:
            raise RuntimeError(f"Newton : |g(z*)| = {self.residu_equilibre:.1e} > {tol:.0e}")
        return z

    def resoudre(self, nus, t):
        """Trajectoires (Q, len(t), N) et équilibres (Q, N) décodés ; latents dans self.latents."""
        Z = self.trajectoires_latentes(nus, t)
        Zs = self.equilibres_latents(nus, z_init=Z[:, -1])
        self.latents = (Z, Zs)
        return self.decoder(Z, nus), self.decoder(Zs, nus)

    def trajectoires(self, nus, t):
        return self.resoudre(nus, t)[0]

    def equilibres(self, nus):
        return self.decoder(self.equilibres_latents(nus), nus)

    def stabilite(self, nus, Zs=None):
        """max_i Re lambda_i(d_z g(z*, nu_q)), (Q,) : < 0 si l'équilibre est attractif."""
        nus, p, A, b = self.materiaux(nus)
        Zs = self.equilibres_latents(nus) if Zs is None else Zs
        return np.linalg.eigvals(np.asarray(self._dg(self.v.theta, jnp.asarray(Zs), p, A, b))).real.max(axis=-1)

    def energie(self, Z, nus):
        """Psi_nu(D(z)) = 1/2 <D, -A D>_h - <b, D>_h aux points Z (Q, ..., d_u) : (Q, ...)."""
        D = self.decoder(Z, nus)
        A, b = operateurs(self.affine, nus)
        h = self.pb.h
        return h * (0.5 * np.einsum("q...i,qij,q...j->q...", D, -A, D) - np.einsum("q...i,qi->q...", D, b))

    def fermeture(self, source, nus, t):
        """Projection D(E(u); nu) contre dynamique latente, sur les matériaux nus (cf. DynamiqueLatente.fermeture)."""
        U, U_eq = source.resoudre(nus, t)
        Up, Ups = self.decoder(self.encoder(U), nus), self.decoder(self.encoder(U_eq), nus)
        Ud, Uds = self.resoudre(nus, t)
        rel = lambda V: (np.linalg.norm(V - U, axis=-1) / np.linalg.norm(U, axis=-1)).max(axis=-1)
        dT = lambda V: np.abs(temperature_moyenne(V) - temperature_moyenne(U)).max(axis=-1)
        dTs = lambda V: np.abs(temperature_moyenne(V) - temperature_moyenne(U_eq))
        d = {"projection : rel. max_t L2_x": rel(Up), "dynamique : rel. max_t L2_x": rel(Ud),
             "projection : max_t |dT|": dT(Up), "dynamique : max_t |dT|": dT(Ud),
             "projection : |dT*|": dTs(Ups), "dynamique : |dT*|": dTs(Uds)}
        return {k: (float(v.mean()), float(v.max())) for k, v in d.items()}

    def minimum_global(self, nus, Zs=None):
        """Céa sur la variété : |D(z*) - u*|_E (équilibre de Galerkin) et |D(E u*) - u*|_E (projection de u*), (Q,)
        chacun. Le premier est le plus petit si z* est le minimum global de Psi_nu o D."""
        nus = np.atleast_2d(np.asarray(nus, dtype=float))
        Zs = self.equilibres_latents(nus) if Zs is None else Zs
        A, b = operateurs(self.affine, nus)
        us = np.linalg.solve(A, -b[..., None])[..., 0]
        nE = lambda e: np.sqrt(self.pb.h * np.einsum("qi,qij,qj->q", e, -A, e))
        return nE(self.decoder(Zs, nus) - us), nE(self.decoder(self.encoder(us), nus) - us)

    def borne_a_posteriori(self, nus, n_s=2000, paquet=25):
        """Borne a posteriori sur [0, 1], instants t = s^2 (n_s + 1) : pour chaque matériau et chaque instant,
            gauche(t) = |e(t)|_h^2 + int_0^t |e|_E^2,   droite(t) = |e(0)|_h^2 + int_0^t |r|_E*^2,
        e = u - D(z(t)) (u exacte), r = (I - J J^+) f(D(z)) ; intégrales par les trapèzes. Renvoie t, gauche, droite."""
        nus = np.atleast_2d(np.asarray(nus, dtype=float))
        t = (np.arange(n_s + 1) / n_s)**2
        h, G, D = self.pb.h, [], []
        cumul = lambda f: np.concatenate([np.zeros((len(f), 1)),
                                          np.cumsum(0.5 * (f[:, 1:] + f[:, :-1]) * np.diff(t), axis=1)], axis=1)
        for i in range(0, len(nus), paquet):
            lot = nus[i:i + paquet]
            U, _ = trajectoires_exactes(self.pb, lot, t, self.affine)
            Z = self.trajectoires_latentes(lot, t)
            A, _ = operateurs(self.affine, lot)
            e = U - self.decoder(Z, lot)
            r = self.galerkin(Z, lot)[1]
            e2 = h * np.sum(e**2, axis=-1)
            eE = h * np.einsum("qti,qij,qtj->qt", e, -A, e)
            rE = h * np.einsum("qti,qij,qtj->qt", r, np.linalg.inv(-A), r)
            G.append(e2 + cumul(eE))
            D.append(e2[:, :1] + cumul(rE))
        return t, np.concatenate(G), np.concatenate(D)
