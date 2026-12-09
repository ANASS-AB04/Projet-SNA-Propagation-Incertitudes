"""Choix du modèle réduit : POD (Galerkin linéaire, reduction/lineaire.py) ou PINN (reduction/pinn.py).

    modele = charger_modele("pod", "conductivite")      # ou "pinn"
    U = modele.trajectoires(nus, t)                      # (n, len(t), N), aux noeuds de production
    U_eq = modele.equilibres(nus)                        # (n, N)

POD : construite comme dans main_reduction.py (400 premiers matériaux de main.py, d_u = d_nu = 2 par défaut), puis
évaluée en lot par la décomposition hors ligne / en ligne (Benner et al., 2015) : A(nu) et b(nu) sont affines en nu,
donc Ahat(nu~) = Ahat_0 + sum_m nu~_m Ahat_m et chat(nu~) = chat_0 + sum_m nu~_m chat_m, nu~ = D_nu(E_nu(nu)) ; la
trajectoire latente est exacte (diagonalisation d x d en lot). Vérifiée contre GalerkinLineaire au chargement.
PINN : réseaux de main_pinn.py (resultats/pinn_{cas}_transitoire.pkl et _stationnaire.pkl), importés à la demande :
la POD ne dépend pas de JAX.
"""
from pathlib import Path

import numpy as np

from chaleur.cas import CAS, M
from reduction.lineaire import POD, SousEspaceActif, GalerkinLineaire

RESULTATS = Path(__file__).resolve().parents[1] / "resultats"


class ModelePOD:
    """Galerkin linéaire POD + sous-espace actif, évalué en lot par sa décomposition affine."""

    def __init__(self, nom, d_u=2, d_nu=2, n_app=400, dossier=RESULTATS):
        cas = CAS[nom]
        pb = cas.probleme()
        d = np.load(Path(dossier) / f"monte_carlo_{nom}.npz")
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

    def trajectoires(self, nus, t):
        A, c = self.operateurs(nus)
        lam, Q = np.linalg.eigh(A)
        zs = np.linalg.solve(A, -c[..., None])[..., 0]
        w = np.einsum("nji,nj->ni", Q, self.z0 - zs)                         # Q^T (z0 - z*)
        Z = zs[:, None, :] + np.einsum("nij,ntj->nti", Q, np.exp(lam[:, None, :] * np.asarray(t)[None, :, None]) * w[:, None, :])
        return self.ubar + Z @ self.V.T

    def equilibres(self, nus):
        A, c = self.operateurs(nus)
        return self.ubar + np.linalg.solve(A, -c[..., None])[..., 0] @ self.V.T

    def verifier(self, nus, t):
        """Décomposition affine en lot = GalerkinLineaire (assemblage complet, matériau par matériau)."""
        r = self.rom
        U = np.array([r.pod.decoder(r.trajectoire(r.materiau.encoder(nu), t)) for nu in nus])
        U_eq = np.array([r.pod.decoder(r.equilibre(r.materiau.encoder(nu))) for nu in nus])
        e = max(np.abs(self.trajectoires(nus, t) - U).max(), np.abs(self.equilibres(nus) - U_eq).max())
        assert e < 1e-12, f"décomposition affine : écart {e:.1e} à GalerkinLineaire"
        self.ecart_galerkin = e


class ModelePINN:
    """Les deux PINN d'un cas (transitoire et stationnaire), évalués aux noeuds de production."""

    def __init__(self, nom, dossier=RESULTATS):
        from reduction.pinn import charger                              # JAX seulement si on s'en sert
        fichiers = [Path(dossier) / f"pinn_{nom}_{p}.pkl" for p in ("transitoire", "stationnaire")]
        manquants = [f.name for f in fichiers if not f.exists()]
        if manquants:
            raise FileNotFoundError(f"{', '.join(manquants)} : lancer d'abord python main_pinn.py --cas {nom}")
        (self.tr, self.p_tr, self.info_tr), (self.st, self.p_st, self.info_st) = (charger(f) for f in fichiers)
        self.nom, self.x = nom, CAS[nom].probleme().x

    def __str__(self):
        c = self.tr.cfg
        return f"PINN ({c.profondeur} x {c.largeur}, Adam {c.adam} + L-BFGS {c.lbfgs})"

    def trajectoires(self, nus, t):
        return self.tr.evaluer(self.p_tr, nus, self.x, t, paquet=256)

    def equilibres(self, nus):
        return self.st.evaluer(self.p_st, nus, self.x)


def charger_modele(methode, nom, **options):
    """Modèle réduit `methode` ("pod" ou "pinn") du cas `nom` ("conductivite" ou "source")."""
    if methode == "pod":
        return ModelePOD(nom, **options)
    if methode == "pinn":
        return ModelePINN(nom, **options)
    raise ValueError(f"méthode inconnue : {methode} (pod ou pinn)")
