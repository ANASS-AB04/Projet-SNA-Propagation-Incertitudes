"""Vérification du code JAX : modèle complet en lot, références continues, métriques et PINN (CPU, ≈ 2 min).

Chaque test compare à une valeur connue (solveur de production, formule fermée, différences finies) et s'arrête sur
un assert s'il sort de sa tolérance :
    1. modèle complet JAX : opérateur identique à Chaleur1D, trajectoires = BDF serré, équilibre = spsolve ;
    2. références continues : équilibre exact (différences finies nodalement exactes en conductivité, ordre 1 en
       source), série exacte du cas source (équilibre, EDP) ;
    3. métriques : W1, KS contre scipy ; W1, W2, KS contre des formules fermées ;
    4. lois JAX des matériaux contre scipy (moments, Kolmogorov-Smirnov) ;
    5. PINN : dérivées automatiques contre différences finies (y compris unilatérales aux interfaces), contraintes
       exactes (condition initiale, bords, continuité), résidu et sauts de flux nuls pour l'équilibre exact ;
    6. entraînement court sur k = 1, f = 0, dont la solution est exp(-pi^2 t) sin(pi x) : erreur max < 1e-3.
"""
import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

RACINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RACINE))                                    # rend les paquets importables
from chaleur.solveurs_jax import ChaleurJAX                            # float64 de JAX : en premier
import jax
import jax.numpy as jnp
import optax

from chaleur import metriques as met
from chaleur.cas import CAS, M, Cas, nominale, identite, temperature_moyenne
from chaleur.monte_carlo import tirer
from chaleur.solveurs import transitoire, stationnaire
from reduction.pinn import PINN, Config, X_INTERFACES
from validation.solutions_exactes import (donnees_par_zone, equilibre_exact, coefficients_equilibre,
                                          T_equilibre_exact, transitoire_source_exact)

t = np.linspace(0, 1, 51)
debut = time.perf_counter()


def titre(s):
    print(f"\n{s}")


# 1. Modèle complet JAX -------------------------------------------------------------------------------------------
titre("1. Modèle complet JAX contre le solveur de production (20 matériaux par cas)")
for nom, cas in CAS.items():
    pb = cas.probleme()
    mod = ChaleurJAX(pb, t)
    nus = tirer([cas.loi] * M, 20, 3)
    e_A = max(np.abs(np.asarray(mod.operateur(nu)[0]) - pb.operateur(nu)[0].toarray()).max() for nu in nus)
    e_b = max(np.abs(np.asarray(mod.operateur(nu)[1]) - pb.operateur(nu)[1]).max() for nu in nus)
    U, u_eq = mod.trajectoires(nus, paquet=8)
    e_serre = max(np.abs(U[i] - transitoire(pb, nu, t, rtol=1e-11, atol=1e-13)).max() for i, nu in enumerate(nus))
    e_prod = max(np.abs(U[i] - transitoire(pb, nu, t)).max() for i, nu in enumerate(nus))
    e_eq = max(np.abs(u_eq[i] - stationnaire(pb, nu)).max() for i, nu in enumerate(nus))
    A = np.asarray(jax.vmap(lambda nu: mod.operateur(nu)[0])(jnp.asarray(nus[:4])))
    w, Q = np.linalg.eigh(A)
    e_expm = np.abs(np.asarray(jax.scipy.linalg.expm(mod.dt * jnp.asarray(A)))
                    - np.einsum("nij,nj,nkj->nik", Q, np.exp(mod.dt * w), Q)).max()
    print(f"  {nom:12s} : |A - A_prod| = {e_A:.0e}, |b - b_prod| = {e_b:.0e} ; |u - BDF(1e-11)| = {e_serre:.1e}, "
          f"|u - BDF(production)| = {e_prod:.1e} ; |u* - spsolve| = {e_eq:.0e} ; |expm - Q e^(dt L) Q^T| = {e_expm:.0e}")
    assert e_A == 0 and e_b == 0 and e_serre < 1e-9 and e_prod < 2e-6 and e_eq < 1e-13 and e_expm < 1e-13

# 2. Références continues -----------------------------------------------------------------------------------------
titre("2. Références continues")
for nom, cas in CAS.items():
    nus = tirer([cas.loi] * M, 10, 4)
    k, f = donnees_par_zone(cas, nus)
    a, b = coefficients_equilibre(k, f)
    xi = X_INTERFACES[:, None]
    flux = np.abs(k[:, :-1] * (-f[:, :-1] / k[:, :-1] * xi.T + a[:, :-1]) - k[:, 1:] * (-f[:, 1:] / k[:, 1:] * xi.T + a[:, 1:])).max()
    sauts_u = np.abs(np.diff([equilibre_exact(k, f, [x0 - 1e-15, x0 + 1e-15]) for x0 in X_INTERFACES], axis=-1)).max()
    ecarts = []
    for N in (50, 101, 203):
        pb = cas.probleme(N=N)
        ecarts.append(np.abs(np.array([stationnaire(pb, nu) for nu in nus]) - equilibre_exact(k, f, pb.x)).max())
    x = np.linspace(0, 1, 20001)
    T_trap = equilibre_exact(k, f, x).sum(axis=1) * (x[1] - x[0])
    e_T = np.abs(T_trap - T_equilibre_exact(k, f)).max()
    ordre = np.log2(ecarts[0] / ecarts[2]) / 2
    print(f"  {nom:12s} équilibre exact : sauts de flux {flux:.0e}, de u {sauts_u:.0e} ; |T* - trapèzes fins| = {e_T:.0e} ; "
          f"|u*_DF - exact| à N = 50, 101, 203 : {' '.join(f'{e:.1e}' for e in ecarts)}")
    assert flux < 1e-14 and sauts_u < 1e-13 and e_T < 1e-9
    if nom == "conductivite":
        assert max(ecarts) < 1e-13                                      # schéma nodalement exact (k, f constants par zone)
    else:
        assert abs(ordre - 1) < 0.05, ordre                            # source prise aux noeuds : ordre 1
cas = CAS["source"]
s = tirer([cas.loi] * M, 4, 5)
x = np.linspace(0, 1, 401)[1:-1]
U = transitoire_source_exact(s, x, np.array([0.0, 0.02, 60.0]))
e_inf = np.abs(U[:, -1] - equilibre_exact(np.ones_like(s), s, x)).max()
dt_, dx_, xs = 1e-5, 1e-4, np.array([0.1, 0.25, 0.5, 0.6, 0.9])
u_t = (transitoire_source_exact(s, xs, [0.1 + dt_]) - transitoire_source_exact(s, xs, [0.1 - dt_]))[:, 0] / (2 * dt_)
ux = [transitoire_source_exact(s, xs + d, [0.1])[:, 0] for d in (-dx_, 0, dx_)]
res = np.abs(u_t - (ux[0] - 2 * ux[1] + ux[2]) / dx_**2 - s[:, np.minimum((xs * M).astype(int), M - 1)]).max()
pb = cas.probleme()
U_df = ChaleurJAX(cas.probleme(N=611), t).trajectoires(s, paquet=4)[0][:, :, 11::12]
e_df = np.abs(transitoire_source_exact(s, pb.x, t) - U_df).max()
print(f"  série exacte (source) : |u(t = 60) - u*| = {e_inf:.0e}, résidu de l'EDP (différences centrées) = {res:.0e}, "
      f"|série - DF (N + 1 = 612)| = {e_df:.1e} (ordre 1 de la DF)")
assert e_inf < 1e-14 and res < 1e-6 and e_df < 2e-4

# 3. Métriques ----------------------------------------------------------------------------------------------------
titre("3. Métriques")
rng = np.random.default_rng(0)
e_scipy = 0.0
for n, m in [(300, 700), (256, 1024), (37, 101)]:
    A_, B_ = rng.standard_normal(n), 0.3 + 1.2 * rng.standard_normal(m)
    e_scipy = max(e_scipy, abs(met.wasserstein(A_, B_) - stats.wasserstein_distance(A_, B_)),
                  abs(met.kolmogorov_smirnov(A_, B_) - stats.ks_2samp(A_, B_).statistic))
L = 2**16
z = stats.norm.ppf((np.arange(L) + 0.5) / L)
u01 = (np.arange(L) + 0.5) / L
fermees = {"W1(N(0,1), N(0.7,1)) = 0.7": (met.wasserstein(z, z + 0.7), 0.7),
           "W2(N(0,1), N(1,4)) = sqrt 2": (met.wasserstein(z, 1 + 2 * z, 2), np.sqrt(2)),
           "W1(N(0,1), N(0,4)) = sqrt(2/pi)": (met.wasserstein(z, 2 * z), np.sqrt(2 / np.pi)),
           "KS(U(0,1), U(0.1,1.1)) = 0.1": (met.kolmogorov_smirnov(u01, u01 + 0.1), 0.1)}
e_fermees = max(abs(a - b) for a, b in fermees.values())
Q = met.quantiles_moyens(rng.standard_normal(4096), 2**14)
print(f"  W1, KS contre scipy : {e_scipy:.0e} ; formules fermées : {e_fermees:.0e} ; "
      f"quantiles moyens : moyenne conservée, croissants = {bool(np.all(np.diff(Q) >= 0))}")
assert e_scipy < 1e-12 and e_fermees < 1e-3 and np.all(np.diff(Q) >= 0)

# 4. Lois JAX des matériaux ---------------------------------------------------------------------------------------
titre("4. Lois des matériaux en JAX contre scipy (10^5 tirages)")
for nom, cas in CAS.items():
    pinn = PINN(nom, Config(probleme="stationnaire", largeur=8, profondeur=1))
    nu = np.asarray(pinn.tirer_nu(jax.random.PRNGKey(1), (100_000,), jnp.float64))
    p = stats.kstest(nu, cas.loi.cdf).pvalue
    pn = np.asarray(pinn.normaliser(jnp.asarray(nu)))
    print(f"  {nom:12s} : p-valeur KS = {p:.2f} ; p normalisée : moyenne {pn.mean():+.3f}, écart-type {pn.std():.3f}")
    assert p > 1e-3 and abs(pn.mean()) < 0.02 and abs(pn.std() - 1) < 0.02

# 5. PINN : dérivées, contraintes, résidu ------------------------------------------------------------------------
titre("5. PINN (poids aléatoires) : dérivées, contraintes exactes, résidu de l'équilibre exact")
for probleme in ("transitoire", "stationnaire"):
    pinn = PINN("conductivite", Config(probleme=probleme, largeur=16, profondeur=3))
    params = pinn.init(jax.random.PRNGKey(2))
    p = pinn.normaliser(jnp.array([0.8, 1.3, 0.6]))
    u = lambda x, t, cotes=None: pinn.u(params, x, t, p, cotes)
    e_der = 0.0
    for x0, t0 in [(0.13, 0.4), (0.5, 0.05), (0.81, 0.9)]:
        x0, t0 = jnp.float64(x0), jnp.float64(t0)
        _, u_t, u_x, u_xx = pinn.derivees(params, x0, t0, p)
        d = 1e-4
        fd_x = (u(x0 + d, t0) - u(x0 - d, t0)) / (2 * d)
        fd_xx = (u(x0 + d, t0) - 2 * u(x0, t0) + u(x0 - d, t0)) / d**2
        dt_ = 2e-5                                                    # t / (t + tau) : 3e dérivée plus forte
        fd_t = (u(x0, t0 + dt_) - u(x0, t0 - dt_)) / (2 * dt_) if pinn.transitoire else 0.0
        e_der = max(e_der, abs(u_x - fd_x) / max(1, abs(u_x)), abs(u_xx - fd_xx) / max(1, abs(u_xx)),
                    abs(u_t - fd_t) / max(1, abs(u_t)))
    e_uni = 0.0
    for i, xi in enumerate(X_INTERFACES):
        for c in (-1, 1):
            cotes = tuple(c if j == i else 0 for j in range(M - 1))
            ux = pinn.derivees(params, jnp.float64(xi), jnp.float64(0.3), p, cotes)[2]
            d = 1e-5 * c
            fd = (-3 * u(xi, 0.3) + 4 * u(xi + d, 0.3) - u(xi + 2 * d, 0.3)) / (2 * d)   # unilatérale, ordre 2
            e_uni = max(e_uni, abs(ux - fd) / max(1, abs(ux)))
    xs = jnp.linspace(0, 1, 101)
    bords = max(abs(u(0.0, t0)) + abs(u(1.0, t0)) for t0 in (0.0, 0.3, 1.0))
    ci = float(jnp.abs(jax.vmap(lambda x: u(x, 0.0))(xs) - jnp.sin(jnp.pi * xs)).max()) if pinn.transitoire else 0.0
    cont = max(abs(u(xi, 0.3, tuple(-1 if j == i else 0 for j in range(M - 1)))
                   - u(xi, 0.3, tuple(1 if j == i else 0 for j in range(M - 1)))) for i, xi in enumerate(X_INTERFACES))
    print(f"  {probleme:12s} : dérivées / différences finies {e_der:.0e}, unilatérales {e_uni:.0e} ; "
          f"|u(0)| + |u(1)| = {bords:.0e}, condition initiale {ci:.0e}, continuité aux interfaces {cont:.0e}")
    assert e_der < 1e-6 and e_uni < 1e-6 and bords < 1e-15 and ci < 1e-15 and cont == 0

for nom, cas in CAS.items():                                           # résidu et sauts de l'équilibre exact
    pinn = PINN(nom, Config(probleme="stationnaire", largeur=8, profondeur=1))
    nu = tirer([cas.loi] * M, 1, 6)
    k, f = donnees_par_zone(cas, nu)
    a, b = coefficients_equilibre(k, f)
    k, f, a, b = (jnp.asarray(v[0]) for v in (k, f, a, b))

    def u_exact(params, x, t, p, cotes=None):
        m = jnp.minimum(jnp.floor(x * M).astype(int), M - 1)
        if cotes is not None:                                         # interface i : zone i à gauche, i + 1 à droite
            i = [j for j, c in enumerate(cotes) if c != 0][0]
            m = i if cotes[i] < 0 else i + 1
        return -f[m] / (2 * k[m]) * x**2 + a[m] * x + b[m]

    pinn.u = u_exact
    lot = pinn.tirer_lot(jax.random.PRNGKey(3), 3000, 200)
    m = np.minimum((np.asarray(lot["x"]) * M).astype(int), M - 1)
    lot.update(k=k[m], f=f[m], k_g=jnp.stack([jnp.full(200, k[i]) for i in range(M - 1)]),
               k_d=jnp.stack([jnp.full(200, k[i + 1]) for i in range(M - 1)]))
    P, (P_int, P_if) = pinn.perte(None, lot)
    print(f"  {nom:12s} : perte de l'équilibre exact = {float(P):.0e} (intérieur {float(P_int):.0e}, interfaces {float(P_if):.0e})")
    assert float(P) < 1e-20

# 6. Entraînement court sur une solution exacte -------------------------------------------------------------------
titre("6. Entraînement court : k = 1, f = 0, u = exp(-pi^2 t) sin(pi x)")
zero = lambda x, nu: np.zeros_like(np.asarray(x, dtype=float))
jouet = Cas("jouet", nominale, zero, CAS["source"].loi, identite, identite)
pinn = PINN("jouet", Config(probleme="transitoire", largeur=24, profondeur=2), cas=jouet)
params = pinn.init(jax.random.PRNGKey(4))
opt = optax.adam(optax.exponential_decay(3e-3, 1500, 0.05))
etat = opt.init(params)


@jax.jit
def pas(params, etat, cle):
    P, g = jax.value_and_grad(lambda q: pinn.perte(q, pinn.tirer_lot(cle, 768, 64))[0])(params)
    maj, etat = opt.update(g, etat, params)
    return optax.apply_updates(params, maj), etat, P


cle = jax.random.PRNGKey(5)
for _ in range(1500):
    cle, sous = jax.random.split(cle)
    params, etat, P = pas(params, etat, sous)
lot = pinn.tirer_lot(jax.random.PRNGKey(6), 1536, 128)
f_perte = lambda q: pinn.perte(q, lot)[0]
opt2 = optax.lbfgs()
etat2 = opt2.init(params)
vg = optax.value_and_grad_from_state(f_perte)


@jax.jit
def pas2(params, etat):
    P, g = vg(params, state=etat)
    maj, etat = opt2.update(g, etat, params, value=P, grad=g, value_fn=f_perte)
    return optax.apply_updates(params, maj), etat, P


for _ in range(800):
    params, etat2, P = pas2(params, etat2)
pb = CAS["source"].probleme()
U = pinn.evaluer(params, np.ones((1, M)), pb.x, t)[0]
U_ex = np.exp(-np.pi**2 * t)[:, None] * np.sin(np.pi * pb.x)
e = np.abs(U - U_ex).max()
print(f"  après 1500 itérations d'Adam et 800 de L-BFGS : perte {float(P):.1e}, max |u_theta - u| = {e:.1e}")
assert e < 1e-3

print(f"\nVérification du code JAX (modèle complet, références, métriques, PINN) : OK ({time.perf_counter() - debut:.0f} s)")
