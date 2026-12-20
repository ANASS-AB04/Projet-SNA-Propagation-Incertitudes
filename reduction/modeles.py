"""Choix du modèle réduit : POD (Galerkin linéaire, reduction/lineaire.py) ou PINN (reduction/pinn.py).

    modele = charger_modele("pod", "conductivite")      # ou "pinn", ou "complet" (modèle complet, même interface)
    U = modele.trajectoires(nus, t)                      # (n, len(t), N), aux noeuds de production
    U_eq = modele.equilibres(nus)                        # (n, N)

Tous dérivent de ModeleParametrique (nu -> u(t; nu), u*(nu)) : la propagation (main_comparaison.py,
reduction/liouville.py) ne dépend que de cette interface.

POD : construite comme dans main_reduction.py (400 premiers matériaux de main.py, d_u = d_nu = 2 par défaut), puis
évaluée en lot par la décomposition hors ligne / en ligne (Benner et al., 2015) : A(nu) et b(nu) sont affines en nu,
donc Ahat(nu~) = Ahat_0 + sum_m nu~_m Ahat_m et chat(nu~) = chat_0 + sum_m nu~_m chat_m, nu~ = D_nu(E_nu(nu)) ; la
trajectoire latente est exacte (diagonalisation d x d en lot). Vérifiée contre GalerkinLineaire au chargement.
PINN : réseaux de main_pinn.py (resultats/pinn_{cas}_transitoire.pkl et _stationnaire.pkl), importés à la demande :
la POD ne dépend pas de JAX.
"""
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from chaleur.cas import CAS, M, N, suffixe_maillage
from reduction.lineaire import POD, SousEspaceActif, GalerkinLineaire

RESULTATS = Path(__file__).resolve().parents[1] / "resultats"


class ModeleParametrique(ABC):
    """Modèle paramétrique nu -> u(t; nu) et u*(nu), évalué en lot aux noeuds de production."""

    @abstractmethod
    def trajectoires(self, nus, t):
        """Champs u(t_j; nu_i) : tableau (n, len(t), N)."""

    @abstractmethod
    def equilibres(self, nus):
        """Équilibres u*(nu_i) : tableau (n, N)."""

    def resoudre(self, nus, t):
        """Trajectoires et équilibres ensemble (un modèle peut les calculer en une passe)."""
        return self.trajectoires(nus, t), self.equilibres(nus)


class ModelePOD(ModeleParametrique):
    """Galerkin linéaire POD + sous-espace actif, évalué en lot par sa décomposition affine. N : maillage (clichés de
    main.py --N N, resultats/monte_carlo_{nom}[_N<N>].npz)."""

    def __init__(self, nom, d_u=2, d_nu=2, n_app=400, dossier=RESULTATS, N=N):
        cas = CAS[nom]
        pb = cas.probleme(N)
        f = Path(dossier) / f"monte_carlo_{nom}{suffixe_maillage(N)}.npz"
        if not f.exists():
            raise FileNotFoundError(f"{f.name} : lancer d'abord python main.py --N {N}")
        d = np.load(f)
        assert np.allclose(pb.x, d["x"]), "maillage différent de celui de main.py"
        U, nus = d["u"][:n_app], d["nu"][:n_app]
        self.nom, self.d_u, self.d_nu = nom, d_u, d_nu
        self.rom = GalerkinLineaire(pb, POD(U, d_u), SousEspaceActif(pb, nus, d_nu, cas.phi, cas.phi_inv))
        V, ub = self.rom.pod.V, self.rom.pod.ubar
        A0, b0 = pb.operateur(np.zeros(M))
        self.A0, self.c0 = V.T @ (A0 @ V), V.T @ (A0 @ ub + b0)
        Am, cm = [], []
        for m in range(M):
            A, b = pb.operateur(np.eye(M)[m])
            Am.append(V.T @ ((A - A0) @ V))
            cm.append(V.T @ ((A - A0) @ ub + b - b0))
        self.Am, self.cm = np.array(Am), np.array(cm)
        self.V, self.ubar, self.z0 = V, ub, self.rom.z0
        self.verifier(d["nu"][n_app:n_app + 5], d["t"])

    def __str__(self):
        return f"POD (d_u = {self.d_u}, d_nu = {self.d_nu})"

    def operateurs(self, nus):
        nt = self.rom.materiau.decoder(self.rom.materiau.encoder(np.atleast_2d(nus)))
        return self.A0 + np.einsum("nm,mij->nij", nt, self.Am), self.c0 + nt @ self.cm

    def trajectoires_latentes(self, nus, t):
        """z(t) exactes, (n, len(t), d_u) : z(t) = z* + Q exp(lam t) Q^T (z0 - z*), Ahat = Q diag(lam) Q^T."""
        A, c = self.operateurs(nus)
        lam, Q = np.linalg.eigh(A)
        zs = np.linalg.solve(A, -c[..., None])[..., 0]
        w = np.einsum("nji,nj->ni", Q, self.z0 - zs)                         # Q^T (z0 - z*)
        return zs[:, None, :] + np.einsum("nij,ntj->nti", Q, np.exp(lam[:, None, :] * np.asarray(t)[None, :, None]) * w[:, None, :])

    def trajectoires(self, nus, t):
        return self.ubar + self.trajectoires_latentes(nus, t) @ self.V.T

    def equilibres_latents(self, nus):
        """z*(nu~), (n, d_u) : Ahat z* + chat = 0."""
        A, c = self.operateurs(nus)
        return np.linalg.solve(A, -c[..., None])[..., 0]

    def equilibres(self, nus):
        return self.ubar + self.equilibres_latents(nus) @ self.V.T

    def verifier(self, nus, t):
        """Décomposition affine en lot = GalerkinLineaire (assemblage complet, matériau par matériau)."""
        r = self.rom
        U = np.array([r.pod.decoder(r.trajectoire(r.materiau.encoder(nu), t)) for nu in nus])
        U_eq = np.array([r.pod.decoder(r.equilibre(r.materiau.encoder(nu))) for nu in nus])
        e = max(np.abs(self.trajectoires(nus, t) - U).max(), np.abs(self.equilibres(nus) - U_eq).max())
        assert e < 1e-12, f"décomposition affine : écart {e:.1e} à GalerkinLineaire"
        self.ecart_galerkin = e


class ModelePINN(ModeleParametrique):
    """Les deux PINN d'un cas (transitoire et stationnaire), évalués aux noeuds de production."""

    def __init__(self, nom, dossier=RESULTATS, N=N):
        from reduction.pinn import charger                              # JAX seulement si on s'en sert
        fichiers = [Path(dossier) / f"pinn_{nom}_{p}.pkl" for p in ("transitoire", "stationnaire")]
        manquants = [f.name for f in fichiers if not f.exists()]
        if manquants:
            raise FileNotFoundError(f"{', '.join(manquants)} : lancer d'abord python main_pinn.py --cas {nom}")
        (self.tr, self.p_tr, self.info_tr), (self.st, self.p_st, self.info_st) = (charger(f) for f in fichiers)
        self.nom, self.x = nom, CAS[nom].probleme(N).x                  # réseau continu en x : tout maillage

    def __str__(self):
        c = self.tr.cfg
        return f"PINN ({c.profondeur} x {c.largeur}, Adam {c.adam} + L-BFGS {c.lbfgs})"

    def trajectoires(self, nus, t):
        return self.tr.evaluer(self.p_tr, nus, self.x, t, paquet=256)

    def equilibres(self, nus):
        return self.st.evaluer(self.p_st, nus, self.x)


class ModeleComplet(ModeleParametrique):
    """Modèle complet (différences finies, N noeuds, exact en temps : chaleur/solveurs_jax.py) sous la même interface.

    Sert de plancher aux propagations (erreur de quadrature seule). JAX importé à la demande.
    """

    def __init__(self, nom, paquet=256, N=N):
        self.nom, self.pb, self.paquet = nom, CAS[nom].probleme(N), paquet
        self._solveurs = {}                                             # un ChaleurJAX par grille en temps

    def __str__(self):
        return f"complet (N = {len(self.pb.x)}, exact en temps)"

    def resoudre(self, nus, t):
        from chaleur.solveurs_jax import ChaleurJAX                     # JAX seulement si on s'en sert
        t = np.asarray(t, dtype=float)
        cle = (len(t), float(t[0]), float(t[-1]))                       # grille uniforme : (taille, début, fin)
        if cle not in self._solveurs:
            self._solveurs[cle] = ChaleurJAX(self.pb, t)
        return self._solveurs[cle].trajectoires(np.atleast_2d(nus), paquet=self.paquet)

    def trajectoires(self, nus, t):
        return self.resoudre(nus, t)[0]

    def equilibres(self, nus):
        return self.resoudre(nus, [0.0, 1.0])[1]


def charger_modele(methode, nom, **options):
    """Modèle `methode` ("pod", "pinn" ou "complet") du cas `nom` ("conductivite" ou "source")."""
    if methode == "pod":
        return ModelePOD(nom, **options)
    if methode == "pinn":
        return ModelePINN(nom, **options)
    if methode == "complet":
        return ModeleComplet(nom, **options)
    raise ValueError(f"méthode inconnue : {methode} (pod, pinn ou complet)")
