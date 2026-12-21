"""PINN paramétriques en JAX pour l'équation de la chaleur 1D à conductivité OU source aléatoire.

Un réseau u_theta(x, t; nu) approche la solution du problème continu pour tous les matériaux nu de la loi, sans aucune
simulation : seule l'EDP entre dans la perte (Raissi et al., 2019 ; version paramétrique : Sun et al., 2020).

Ansatz (deux réseaux séparés, tanh) :
    transitoire  : u  = sin(pi x) + x (1 - x) t / (t + tau) N(z),   z = (2x - 1, 3|x - 1/3| - 1, 3|x - 2/3| - 1,
                                                                          2 sqrt(t) - 1, p)
    stationnaire : u* = x (1 - x) N*(z*),                           z* = (2x - 1, 3|x - 1/3| - 1, 3|x - 2/3| - 1, p)
    - condition initiale, conditions de Dirichlet et continuité de u aux interfaces exactes (Lagaris et al., 1998) ;
    - t / (t + tau), tau = 1/pi^2 (décroissance du premier mode) : N reste d'ordre 1, car u - u0 ≈ t u_t(0) aux petits
      temps puis tend vers u* - u0 ; avec le facteur t seul, N devrait valoir u_t(0) / (x (1 - x)) ≈ -40 à -100 ;
    - les entrées |x - x_i| laissent u_x sauter aux interfaces, comme la solution (Tseng et al., 2023) ;
    - sqrt(t) suit la couche initiale : les données sont incompatibles aux coins (f + k u0'' != 0 en x = 0, 1) et, en
      conductivité, aux interfaces (flux de u0 discontinu) ;
    - p = (phi(nu) - E phi) / sd phi : variable normalisée du matériau (log k ou s).

Perte = majorant de l'erreur en énergie (pas de poids réglés à la main). Avec r = f_m - u_t + k_m u_xx sur la zone m
et J_i = k_{i+1} u_x(x_i+) - k_i u_x(x_i-), l'erreur e = u_theta - u vérifie, par Poincaré (constante 1/pi) et
|e(x_i)|^2 <= x_i (1 - x_i) ||e_x||^2 (Evans, 2010, §7.1) :
    transitoire  : sup_t ||e(t)||^2 + k_min int ||e_x||^2 dt <= eta^2 = int_0^1 [2/(k_min pi^2) ||r||^2
                                                                      + sum_i 4 x_i (1 - x_i)/k_min J_i^2] dt
    stationnaire : ||e_x||^2 <= eta*^2 = 2/(k_min^2 pi^2) ||r||^2 + sum_i 4 x_i (1 - x_i)/k_min^2 J_i^2
(pour M = 3, 4 x_i (1 - x_i) = 8/9). La perte est un estimateur sans biais de E_nu[eta^2] : collocation renouvelée à
chaque itération, x stratifié par zone, t = s^2 avec le poids 2 s (plus de points aux petits t, sans biais pour
int dt), nu selon sa loi. Optimisation : Adam (taux décroissant) puis L-BFGS sur un jeu fixe (optax).
"""
import pickle
import time
from dataclasses import asdict, dataclass

import numpy as np

from chaleur.solveurs_jax import appareil                              # active le float64 de JAX : en premier
import jax
import jax.numpy as jnp
import optax

from chaleur import metriques as met
from chaleur.cas import CAS, M, temperature_moyenne
from chaleur.monte_carlo import tirer

X_INTERFACES = np.arange(1, M) / M
TAU = float(1 / np.pi**2)                                              # temps de décroissance de sin(pi x), k = 1
C_INTERFACES = X_INTERFACES * (1 - X_INTERFACES)                       # |e(x_i)|^2 <= c_i ||e_x||^2


@dataclass
class Config:
    probleme: str = "transitoire"           # ou "stationnaire"
    largeur: int = 64
    profondeur: int = 4                     # couches cachées
    adam: int = 20000                       # itérations d'Adam
    lbfgs: int = 5000                       # itérations de L-BFGS
    points: int = 8192                      # points intérieurs par itération (répartis entre les M zones)
    points_interface: int = 1024            # par interface et par itération
    lr_debut: float = 1e-3
    lr_fin: float = 1e-5
    suivi: int = 100                        # période de l'historique (itérations)
    materiaux_validation: int = 64          # matériaux de suivi, tirés à part, jamais dans la perte
    graine: int = 0
    float32: bool = False


def constantes_normalisation(cas):
    """(m, s) de la normalisation p = (phi(nu) - m) / s de loi_jax : p suit N(0, 1) (log-normale) ou U(-sqrt 3, sqrt 3)
    (uniforme), composante par composante. Même arithmétique que loi_jax."""
    loi = cas.loi
    if loi.dist.name == "lognorm":
        s = float(np.sqrt(np.log(1 + loi.var() / loi.mean()**2)))
        return float(np.log(loi.mean()) - s**2 / 2), s
    if loi.dist.name == "uniform":
        return float(loi.mean()), float(loi.std())
    raise NotImplementedError(loi.dist.name)


def loi_jax(cas):
    """Tirage de nu et normalisation p = (phi(nu) - m) / s en JAX, pour les lois des deux cas (log-normale, uniforme)."""
    loi, v = cas.loi, np.array([0.5, 1.0, 2.0])
    if loi.dist.name == "lognorm":
        assert np.allclose(cas.phi(v), np.log(v)) and loi.support()[0] == 0
        s = float(np.sqrt(np.log(1 + loi.var() / loi.mean()**2)))
        m = float(np.log(loi.mean()) - s**2 / 2)
        return (lambda cle, forme, dt: jnp.exp(m + s * jax.random.normal(cle, forme, dt))), (lambda nu: (jnp.log(nu) - m) / s)
    if loi.dist.name == "uniform":
        assert np.allclose(cas.phi(v), v)
        (a, b), m, s = map(float, loi.support()), float(loi.mean()), float(loi.std())
        return (lambda cle, forme, dt: a + (b - a) * jax.random.uniform(cle, forme, dt)), (lambda nu: (nu - m) / s)
    raise NotImplementedError(loi.dist.name)


def init_reseau(cle, tailles, dt):
    """Perceptron : poids de Glorot (normale), biais nuls (Glorot & Bengio, 2010)."""
    params = []
    for n_in, n_out in zip(tailles[:-1], tailles[1:]):
        cle, sous = jax.random.split(cle)
        echelle = float(np.sqrt(2.0 / (n_in + n_out)))                  # flottant Python : garde le type dt
        params.append((jax.random.normal(sous, (n_in, n_out), dt) * echelle, jnp.zeros(n_out, dt)))
    return params


def mlp(params, z):
    for W, b in params[:-1]:
        z = jnp.tanh(z @ W + b)
    W, b = params[-1]
    return (z @ W + b)[..., 0]


class PINN:
    """PINN d'un cas (conductivite ou source) pour un problème (transitoire ou stationnaire)."""

    def __init__(self, nom, cfg, cas=None):
        self.nom, self.cas, self.cfg = nom, cas if cas is not None else CAS[nom], cfg     # cas : jouet des tests
        self.transitoire = cfg.probleme == "transitoire"
        assert cfg.probleme in ("transitoire", "stationnaire")
        self.dt = jnp.float32 if cfg.float32 else jnp.float64
        self.a = 1 if self.transitoire else 2                          # puissance de k_min dans les poids
        self.tirer_nu, self.normaliser = loi_jax(self.cas)
        xc = (np.arange(M) + 0.5) / M                                   # données constantes par zone : on le vérifie
        x = np.linspace(0.001, 0.999, 997)
        for nu in tirer([self.cas.loi] * M, 3, 0):
            for g in (self.cas.conductivite, self.cas.source):
                assert np.allclose(g(x, nu), np.asarray(g(xc, nu))[np.minimum((x * M).astype(int), M - 1)])
        self.k_zones = lambda nu: jnp.asarray(self.cas.conductivite(xc, nu), self.dt)
        self.f_zones = lambda nu: jnp.asarray(self.cas.source(xc, nu), self.dt)
        self.n_entrees = 1 + (M - 1) + int(self.transitoire) + M

    # --- Réseau et dérivées ----------------------------------------------------------------------------------------

    def init(self, cle):
        return init_reseau(cle, [self.n_entrees] + [self.cfg.largeur] * self.cfg.profondeur + [1], self.dt)

    def entrees(self, x, t, p, cotes=None):
        """Entrées du réseau en un point ; cotes[i] = -1 ou +1 impose le côté de l'interface i (dérivée unilatérale)."""
        z = [2 * x - 1]
        for i, xi in enumerate(X_INTERFACES):
            c = 0 if cotes is None else cotes[i]
            xi = float(xi)                                              # flottant Python : garde le type de x
            z.append(3 * (jnp.abs(x - xi) if c == 0 else c * (x - xi)) - 1)
        if self.transitoire:
            z.append(2 * jnp.sqrt(t) - 1)
        return jnp.concatenate([jnp.stack(z), p])

    def u(self, params, x, t, p, cotes=None):
        """u_theta en un point (x, t), matériau normalisé p (M,)."""
        N = mlp(params, self.entrees(x, t, p, cotes))
        if self.transitoire:
            return jnp.sin(jnp.pi * x) + x * (1 - x) * t / (t + TAU) * N
        return x * (1 - x) * N

    def derivees(self, params, x, t, p, cotes=None):
        """u, u_t, u_x, u_xx en un point, par différentiation automatique en mode direct."""
        ux = lambda y: jax.jvp(lambda z: self.u(params, z, t, p, cotes), (y,), (jnp.ones_like(y),))
        (u, u_x), (_, u_xx) = jax.jvp(ux, (x,), (jnp.ones_like(x),))
        if self.transitoire:
            u_t = jax.jvp(lambda s: self.u(params, x, s, p, cotes), (t,), (jnp.ones_like(t),))[1]
        else:
            u_t = jnp.zeros_like(u)
        return u, u_t, u_x, u_xx

    def saut(self, params, i, t, p, k_g, k_d):
        """Saut de flux J_i = k_d u_x(x_i+) - k_g u_x(x_i-) à l'interface i."""
        cotes = lambda c: tuple(c if j == i else 0 for j in range(M - 1))
        xi = jnp.asarray(X_INTERFACES[i], self.dt)
        ux_g = self.derivees(params, xi, t, p, cotes(-1))[2]
        ux_d = self.derivees(params, xi, t, p, cotes(+1))[2]
        return k_d * ux_d - k_g * ux_g

    # --- Collocation et perte --------------------------------------------------------------------------------------

    def _temps(self, cle, forme):
        if not self.transitoire:
            return jnp.zeros(forme, self.dt), jnp.ones(forme, self.dt)
        s = 1 - jax.random.uniform(cle, forme, self.dt)                # s dans ]0, 1] : t = s^2 > 0
        return s**2, 2 * s

    def tirer_lot(self, cle, n, n_if):
        """Points de collocation : n intérieurs (stratifiés par zone), n_if par interface ; un matériau par point."""
        c = jax.random.split(cle, 5)
        nz = n // M
        m = jnp.repeat(jnp.arange(M), nz)
        x = (m + jax.random.uniform(c[0], (M * nz,), self.dt)) / M
        t, w_t = self._temps(c[1], (M * nz,))
        nu = self.tirer_nu(c[2], (M * nz, M), self.dt)
        K, F = jax.vmap(self.k_zones)(nu), jax.vmap(self.f_zones)(nu)
        i = jnp.arange(M * nz)
        lot = dict(x=x, t=t, p=self.normaliser(nu), k=K[i, m], f=F[i, m],
                   w=w_t * 2 / (K.min(axis=1)**self.a * np.pi**2))
        t_if, w_if = self._temps(c[3], (M - 1, n_if))
        nu_if = self.tirer_nu(c[4], (M - 1, n_if, M), self.dt)
        K_if = jax.vmap(jax.vmap(self.k_zones))(nu_if)                 # (M - 1, n_if, M)
        lot.update(t_if=t_if, p_if=self.normaliser(nu_if),
                   k_g=jnp.stack([K_if[j, :, j] for j in range(M - 1)]),
                   k_d=jnp.stack([K_if[j, :, j + 1] for j in range(M - 1)]),
                   w_if=w_if * 2 * (M - 1) * jnp.asarray(C_INTERFACES, self.dt)[:, None] / K_if.min(axis=2)**self.a)
        return lot

    def perte(self, params, lot):
        """Estimation sans biais de E_nu[eta^2] : terme intérieur + termes d'interface."""
        _, u_t, _, u_xx = jax.vmap(self.derivees, in_axes=(None, 0, 0, 0))(params, lot["x"], lot["t"], lot["p"])
        P_int = jnp.mean(lot["w"] * (lot["f"] - u_t + lot["k"] * u_xx)**2)
        P_if = 0.0
        for i in range(M - 1):                                          # i : indice statique (fermeture)
            J = jax.vmap(lambda t, p, kg, kd: self.saut(params, i, t, p, kg, kd))(
                lot["t_if"][i], lot["p_if"][i], lot["k_g"][i], lot["k_d"][i])
            P_if = P_if + jnp.mean(lot["w_if"][i] * J**2)
        return P_int + P_if, (P_int, P_if)

    # --- Évaluation ------------------------------------------------------------------------------------------------

    def _evaluer(self, params, p, x, t):
        g = lambda p1, tt, xx: self.u(params, xx, tt, p1)
        if self.transitoire:
            return jax.vmap(jax.vmap(jax.vmap(g, (None, None, 0)), (None, 0, None)), (0, None, None))(p, t, x)
        return jax.vmap(jax.vmap(lambda p1, xx: g(p1, jnp.zeros((), self.dt), xx), (None, 0)), (0, None))(p, x)

    def evaluer(self, params, nus, x, t=None, paquet=1024):
        """u_theta aux noeuds x (et instants t) pour chaque matériau : (n, len(t), len(x)) ou (n, len(x)) (numpy)."""
        if not hasattr(self, "_evaluer_jit"):
            self._evaluer_jit = jax.jit(self._evaluer)
        x = jnp.asarray(x, self.dt)
        t = jnp.asarray(np.zeros(1) if t is None else t, self.dt)
        p = self.normaliser(jnp.asarray(nus, self.dt))
        n = len(p)
        morceaux = []
        for i in range(0, n, paquet):
            lot = p[i:i + paquet]
            if len(lot) < paquet:
                lot = jnp.concatenate([lot, jnp.repeat(lot[-1:], paquet - len(lot), axis=0)])
            morceaux.append(np.asarray(self._evaluer_jit(params, lot, x, t), dtype=float))
        return np.concatenate(morceaux)[:n]


# --- Entraînement --------------------------------------------------------------------------------------------------

def suivi_validation(pinn, params, nus, x, t, U_ref):
    """Erreurs sur les matériaux de suivi, contre la référence du problème continu.

    e_L2 : RMS sur les matériaux de sup_t ||e(t)||_L2 (transitoire) ou de ||e||_L2 (stationnaire) ; à comparer à
    sqrt(perte), majorant attendu (divisé par pi en stationnaire : ||e|| <= ||e_x|| / pi).
    """
    h = 1.0 / (len(x) + 1)
    U = pinn.evaluer(params, nus, x, t if pinn.transitoire else None, paquet=len(nus))
    e = U - U_ref
    nx = met.norme_x(e, h)                                              # (n, len(t)) ou (n,)
    sup_t = nx.max(axis=-1) if pinn.transitoire else nx
    rel = sup_t / (met.norme_x(U_ref, h).max(axis=-1) if pinn.transitoire else met.norme_x(U_ref, h))
    eT = np.abs(temperature_moyenne(e))
    eT = eT.max(axis=-1) if pinn.transitoire else eT
    return {"e_L2": float(np.sqrt(np.mean(sup_t**2))), "e_rel_moy": float(rel.mean()), "e_rel_max": float(rel.max()),
            "e_Linf_max": float(np.abs(e).max()), "e_T_moy": float(eT.mean()), "e_T_max": float(eT.max())}


def entrainer(pinn, journal=print):
    """Adam puis L-BFGS ; renvoie les paramètres et l'historique (perte, termes, perte sur un jeu neuf, erreurs)."""
    from validation.solutions_exactes import reference_continue
    cfg, dt = pinn.cfg, pinn.dt
    cle = jax.random.PRNGKey(cfg.graine)
    cle, c_init, c_val, c_fixe = jax.random.split(cle, 4)
    params = pinn.init(c_init)

    # Suivi : matériaux à part et référence du problème continu (jamais dans la perte)
    pb = pinn.cas.probleme()
    t = np.linspace(0, 1, 51)
    nus_val = tirer([pinn.cas.loi] * M, cfg.materiaux_validation, graine=10_000 + cfg.graine)
    U_ref, u_eq_ref, methode = reference_continue(pinn.nom, nus_val, pb.x, t)
    U_ref = U_ref if pinn.transitoire else u_eq_ref
    journal(f"  suivi : {cfg.materiaux_validation} matériaux, référence {'exacte' if not pinn.transitoire else methode}")
    lot_val = pinn.tirer_lot(c_val, 2 * cfg.points, 2 * cfg.points_interface)          # jeu neuf, fixe
    perte_val = jax.jit(lambda p: pinn.perte(p, lot_val)[0])

    total = cfg.adam + cfg.lbfgs
    periode = cfg.suivi * max(1, round(total / 20 / cfg.suivi))         # une vingtaine de lignes de journal
    hist = {k: [] for k in ("iteration", "phase", "lr", "perte", "perte_int", "perte_if", "perte_val", "temps",
                            "e_L2", "e_rel_moy", "e_rel_max", "e_Linf_max", "e_T_moy", "e_T_max")}
    debut = time.perf_counter()

    def noter(it, phase, lr, P, P_int, P_if, params):
        s = suivi_validation(pinn, params, nus_val, pb.x, t, U_ref)
        for k, v in dict(iteration=it, phase=phase, lr=lr, perte=P, perte_int=P_int, perte_if=P_if,
                         perte_val=float(perte_val(params)), temps=time.perf_counter() - debut, **s).items():
            hist[k].append(v)
        if it % periode == 0 or it == total:
            journal(f"    {phase:5s} {it:6d}  perte {P:.2e} (int. {P_int:.1e}, interf. {P_if:.1e}), jeu neuf "
                    f"{hist['perte_val'][-1]:.2e} | erreur L2 {s['e_L2']:.1e}, rel. moy. {s['e_rel_moy']:.1e}, "
                    f"max {s['e_rel_max']:.1e} | |dT| max {s['e_T_max']:.1e} | {hist['temps'][-1]:.0f} s")

    # Adam, taux 1e-3 -> 1e-5 (décroissance exponentielle), collocation renouvelée à chaque itération
    taux = optax.exponential_decay(cfg.lr_debut, max(cfg.adam, 1), cfg.lr_fin / cfg.lr_debut)
    opt = optax.adam(taux)
    etat = opt.init(params)

    @jax.jit
    def pas_adam(params, etat, cle):
        lot = pinn.tirer_lot(cle, cfg.points, cfg.points_interface)
        (P, (P_int, P_if)), g = jax.value_and_grad(pinn.perte, has_aux=True)(params, lot)
        maj, etat = opt.update(g, etat, params)
        return optax.apply_updates(params, maj), etat, P, P_int, P_if

    for it in range(1, cfg.adam + 1):
        cle, sous = jax.random.split(cle)
        params, etat, P, P_int, P_if = pas_adam(params, etat, sous)
        if it % cfg.suivi == 0 or it == 1:
            noter(it, "adam", float(taux(it)), float(P), float(P_int), float(P_if), params)

    # L-BFGS sur un jeu fixe (le jeu neuf de suivi détecte un éventuel surapprentissage)
    if cfg.lbfgs > 0:
        lot_fixe = pinn.tirer_lot(c_fixe, cfg.points, cfg.points_interface)
        f_perte = lambda p: pinn.perte(p, lot_fixe)[0]
        opt2 = optax.lbfgs()
        etat2 = opt2.init(params)
        vg = optax.value_and_grad_from_state(f_perte)

        @jax.jit
        def pas_lbfgs(params, etat):
            P, g = vg(params, state=etat)
            maj, etat = opt2.update(g, etat, params, value=P, grad=g, value_fn=f_perte)
            return optax.apply_updates(params, maj), etat, P

        termes = jax.jit(lambda p: pinn.perte(p, lot_fixe)[1])
        for it in range(cfg.adam + 1, cfg.adam + cfg.lbfgs + 1):
            nouveaux, etat2, P = pas_lbfgs(params, etat2)
            if not np.isfinite(float(P)):
                journal(f"    L-BFGS arrêté à l'itération {it} : perte non finie")
                break
            params = nouveaux
            if it % cfg.suivi == 0:
                P_int, P_if = termes(params)
                lr = float(optax.tree_utils.tree_get(etat2, "learning_rate"))
                noter(it, "lbfgs", lr, float(f_perte(params)), float(P_int), float(P_if), params)
    return params, hist


# --- Sauvegarde ----------------------------------------------------------------------------------------------------

def sauver(fichier, pinn, params, hist):
    with open(fichier, "wb") as f:
        pickle.dump({"cas": pinn.nom, "config": asdict(pinn.cfg), "historique": hist,
                     "params": [(np.asarray(W), np.asarray(b)) for W, b in params],
                     "jax": jax.__version__, "appareil": appareil()}, f)


def charger(fichier):
    """PINN et paramètres enregistrés par sauver (sur l'appareil courant)."""
    with open(fichier, "rb") as f:
        d = pickle.load(f)
    pinn = PINN(d["cas"], Config(**d["config"]))
    params = [(jnp.asarray(W, pinn.dt), jnp.asarray(b, pinn.dt)) for W, b in d["params"]]
    return pinn, params, d
