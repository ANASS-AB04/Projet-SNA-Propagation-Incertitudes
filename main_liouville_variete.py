"""Liouville réduite sur la variété conditionnée : volumes finis upwind par nuage, grille de matériaux latents.

Matériaux latents eta_q = p(nu_q), l'entrée matériau du décodeur, sur une grille tensorielle k^3
(MateriauxLatents.grille) : gaussienne tronquée à ±a et normalisée en conductivité (eta = log k / 0,3 ~ N(0, 1)) ;
loi uniforme exacte en source (eta = (s - 1) sqrt 12 ~ U(-sqrt 3, sqrt 3) : une gaussienne y changerait la loi des
matériaux), grille dilatée à la variance 1 par défaut (les milieux de mailles sous-estiment σ de 1/(2k^2), et T est
affine en eta : moyenne et écart-type exacts). Pour chaque nuage, la loi conditionnelle de z suit (support d'A. Iollo,
p. 3)
    d_t p_q + div_z(g(z, nu_q) p_q) = 0,   p_q(0) ≈ delta_{z0},   mu_t ≈ sum_q w_q D(., nu_q)_# p_q(t),
g étant la vitesse de Galerkin sur la variété (reduction/variete.py). Volumes finis upwind conservatifs sous CFL
(l'algorithme de main_liouville.py), chaque nuage décodé avec son matériau (VolumesFinisNuages), dans une boîte
commune ou une boîte par nuage ; T* par la carte d'équilibre eta_q -> z*(eta_q).

Lignes (caractéristiques sur la grille k^3, k = 10 : 1000 matériaux ; volumes finis sur la grille k_vf^3, k_vf = 6 :
216 nuages, comparés aux caractéristiques de la même dynamique sur les mêmes nœuds ; l'erreur des volumes finis est
celle de chaque nuage et ne dépend pas de leur nombre, alors que le transport coûte environ 0,2 ms par nuage et par
pas à 200 x 80 mailles, pour 5 000 à 16 000 pas) :
    complet, caractéristiques       plancher de quadrature : l'erreur de la grille seule
    POD (nu entier) + Galerkin      caractéristiques et volumes finis
    variété, r = N - 2              caractéristiques et volumes finis (décodeur de main_variete.py, tout le complément)
    variété, r = r(N)               idem, décodeur à r modes (r de main_modes.py ; main_variete.py --modes r)
Diagnostic : les nœuds de la grille hors de la boîte des eta d'apprentissage du décodeur (le réseau y extrapole), leur
poids et leur part de l'écart apparié.
Erreurs : contre la référence à 2^20 tirages du même maillage ; appariées contre le complet aux mêmes nœuds (sans
l'erreur de quadrature) ; volumes finis contre caractéristiques de la même dynamique (l'erreur des volumes finis
seule) ; dans le plan latent, W1 et W2 de chaque nuage au Dirac exact z_q(t) ; contre le continu, l'erreur de
discrétisation des moments (main_modes.py). Bilan : quadrature, réduction, volumes finis, discrétisation, référence.

Études : --quadrature (a, k et variance de la grille, contre QMC ; modèle complet) et --convergence (volumes finis de
50 x 20 à 400 x 160 mailles, 64 nuages : ordre 1 attendu sur les moments, 1/2 en Wasserstein, Delarue & Lagoutière,
2011).

    python main_liouville_variete.py --cas conductivite              # resultats/liouville_variete_conductivite.npz, .png
    python main_liouville_variete.py --cas source --N 101            # autre maillage (suffixe _N101)
    python main_liouville_variete.py --cas source --quadrature --convergence
    python main_liouville_variete.py --cas source --rapide           # essai de bout en bout (dossier temporaire)
    python main_liouville_variete.py --cas source --figure           # figure seule, depuis le .npz
"""
import argparse
import tempfile
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from chaleur.solveurs_jax import appareil                              # active le float64 de JAX : en premier
from chaleur.cas import CAS, N, avertir_maillage, suffixe_maillage, temperature_moyenne
from reduction.liouville import (Caracteristiques, ErreursReference, GalerkinPOD, MateriauxLatents, Statistiques,
                                 VolumesFinisNuages)
from reduction.modeles import RESULTATS, ModeleComplet, ModelePOD
from reduction.variete import GalerkinVariete, charger
from validation.references import moments_quadrature, noeuds_quadrature

COULEURS = {"complet": "0.2", "pod_nu": "#257de0", "variete": "#f47230", "variete_r": "#00b894"}
STYLES = {"car": "-", "commune": "--", "nuage": ":"}
A_ETUDE, K_ETUDE, QMC_ETUDE = (3.0, 4.0, 4.5, 5.0), (4, 6, 8, 10, 12, 16), (8, 10, 12)
GRILLES = ((50, 20), (100, 40), (200, 80), (400, 160))


def dynamiques(nom, n, r, pod3):
    """POD (nu entier) et décodeurs conditionnés disponibles à ce maillage : {clé : (dynamique, étiquette)}."""
    pod = pod3.rom.pod
    dyns = {"pod_nu": (GalerkinPOD(pod3), "POD (ν entier) + Galerkin")}
    fichiers = {"variete": (RESULTATS / f"variete_{nom}_complete{suffixe_maillage(n)}.pkl", f"variété, r = {n - 2}")}
    if r:
        fichiers["variete_r"] = (RESULTATS / f"variete_{nom}_complete_r{r}{suffixe_maillage(n)}.pkl", f"variété, r = {r}")
    for cle, (f, etiquette) in fichiers.items():
        if not f.exists():
            print(f"  {f.name} absent : ligne « {etiquette} » omise (main_variete.py --N {n}"
                  f"{f' --modes {r}' if cle == 'variete_r' else ''})")
            continue
        v, cfg, d = charger(f)
        if not (np.allclose(d["ubar"], pod.ubar) and np.allclose(np.abs(d["V"]), np.abs(pod.modes[:, :2]))):
            raise RuntimeError(f"{f.name} : POD différente de celle de main.py")
        dyns[cle] = (GalerkinVariete(v, etiquette), etiquette)
        dyns[cle][0].n_app = cfg.n_app
    return dyns


def hors_apprentissage(nom, n, n_app, mat, T_red, T_complet):
    """Nœuds de la grille hors de la boîte des eta d'apprentissage du décodeur (le réseau y extrapole) : nombre,
    poids, plus grand écart max_t |ΔT| d'un nœud, et contribution max_t |sum_q w_q ΔT_q| à l'écart apparié de E[T]."""
    from main_variete import materiaux
    from reduction.pinn import constantes_normalisation
    cas = CAS[nom]
    m, s = constantes_normalisation(cas)
    eta_app = (cas.phi(materiaux(nom, n_app, 0, n)[0]) - m) / s
    dehors = np.any((mat.eta < eta_app.min(axis=0)) | (mat.eta > eta_app.max(axis=0)), axis=1)
    dT = T_red - T_complet
    return dict(nombre=int(dehors.sum()), poids=float(mat.poids[dehors].sum()),
                ecart_max=float(np.abs(dT[dehors]).max()) if dehors.any() else 0.0,
                contribution=float(np.abs(mat.poids[dehors] @ dT[dehors]).max()) if dehors.any() else 0.0,
                total=float(np.abs(mat.poids @ dT).max()), eta_max=float(np.abs(eta_app).max()))


def caracteristiques(dyn, mat, t, nom):
    """Caractéristiques exactes de la dynamique latente : statistiques, chemins (Q, len(t), 2), équilibres (Q, 2) et
    T(t) de chaque nœud (Q, len(t))."""
    debut = time.perf_counter()
    Z = dyn.trajectoires_latentes(mat.nus, t)
    Zs = dyn.equilibres_latents(mat.nus, z_init=Z[:, -1]) if dyn.conditionne else dyn.equilibres_latents(mat.nus)
    U, U_eq = VolumesFinisNuages.decoder(dyn, Z, mat.nus), VolumesFinisNuages.decoder(dyn, Zs[:, None], mat.nus)[:, 0]
    s = Statistiques.depuis_atomes(nom, t, U, U_eq, mat.poids, duree=time.perf_counter() - debut)
    return s, Z, Zs, temperature_moyenne(U)


def latents(s, poids):
    """Distances conditionnelles au Dirac exact, pondérées par les nuages : sum_q w_q W1_q(t), (sum_q w_q W2_q^2)^1/2,
    sum_q w_q |dérive_q(t)|, et max_q W1_q(t)."""
    l = s.extra["latent"]
    return dict(W1=poids @ l["W1"], W2=np.sqrt(poids @ l["W2"]**2), derive=poids @ l["derive"], W1_max=l["W1"].max(0))


def ligne(s, err, dyn, apparie=None, contre_car=None, h=None, poids=None):
    """Résumé d'une propagation (dyn : étiquette de la dynamique) : erreurs contre la référence, appariées contre le
    complet, contre les caractéristiques de la même dynamique (volumes finis), distances latentes ; et courbes en t
    pour la figure."""
    k = slice(1, None)
    e = err(s)
    r = dict(nom=s.nom, dyn=dyn, duree=s.duree, ref=e["résumé"], E_T=s.E_T, sd_T=s.sd_T,
             dE_t=np.abs(s.E_T - err.ref.E_T), W1_t=e["W1/sigma T(t)"])
    if apparie is not None:
        r["apparie"] = ErreursReference.contre(apparie, h)(s)["résumé"]
    if contre_car is not None:
        e = ErreursReference.contre(contre_car, h)(s)
        r["vf"] = e["résumé"]
        r["vf_W1_t"] = e["W1/sigma T(t)"]
        r["vf_dE_t"] = np.abs(s.E_T - contre_car.E_T)[k]
    if "latent" in s.extra:
        r["latent"] = latents(s, poids)
        r.update(dt=s.extra["dt"], pas=s.extra["pas"], masse=float(np.abs(s.extra["masse_totale"] - 1).max()),
                 min_P=s.extra["min_P"], bord=s.extra["masse_bord"], bord_w=s.extra["masse_bord_ponderee"],
                 dz=[float(np.median(d)) for d in s.extra["dz"]])
    return r


def imprimer(lignes, titre):
    cles = ["E[T(t)] Linf", "sigma[T(t)] Linf rel.", "E[u] L2 rel.", "max_t W1/sigma", "max_t W2/sigma", "max_t KS",
            "|E[T*]|", "sigma[T*] rel.", "W1/sigma T*"]
    noms = ["E[T] Linf", "σ[T] rel", "E[u] L2r", "W1/σ", "W2/σ", "KS", "|ΔE[T*]|", "σ[T*] rel", "W1/σ T*"]
    print(f"\n{titre}")
    print(f"  {'':34s}" + "".join(f"{x:>10s}" for x in noms))
    for l in lignes.values():
        print(f"  {l['nom']} ({l['duree']:.0f} s)")
        for quoi, e in (("contre la référence", l["ref"]), ("contre le complet (apparié)", l.get("apparie")),
                        ("contre les caractéristiques", l.get("vf"))):
            if e is not None:
                print(f"      {quoi:30s}" + "".join(f"{e[c]:10.1e}" for c in cles))
        if "latent" in l:
            la = l["latent"]
            print(f"      plan latent : sum_q w_q W1_q max_t {la['W1'].max():.2e}, W2 {la['W2'].max():.2e}, dérive "
                  f"{la['derive'].max():.2e} ; |masse - 1| {l['masse']:.0e}, min P {l['min_P']:.0e} ; masse au bord "
                  f"{l['bord']:.0e} (pire nuage), {l['bord_w']:.0e} (pondérée) ; dt {l['dt']:.1e}, {l['pas']} pas au plus")


def etude_quadrature(nom, n, err, t, rapide):
    """Grilles de matériaux latents (a, k, variance) et QMC, modèle complet par les caractéristiques : erreurs des
    moments contre la quadrature déterministe (Gauss-Hermite q = 8 / affine : exacts à l'arrondi près) et des lois
    contre la référence (bruit de la référence compris)."""
    cas, modele, car = CAS[nom], ModeleComplet(nom, N=n), Caracteristiques()
    nus_q, w_q = noeuds_quadrature(nom, 8)
    U, U_eq = modele.resoudre(nus_q, t)
    E_ex, sd_ex = moments_quadrature(nom, np.c_[temperature_moyenne(U), temperature_moyenne(U_eq)], w_q)

    def mesurer(mat):
        s = car.propager(modele, mat, t)
        E, sd = np.append(s.E_T, s.E_Teq), np.append(s.sd_T, s.sd_Teq)
        e = err(s)["résumé"]
        dEr, dsd = (np.abs(E - E_ex)[1:] / sd_ex[1:]).max(), (np.abs(sd - sd_ex)[1:] / sd_ex[1:]).max()
        return dict(Q=len(mat), dE=float(np.abs(E - E_ex).max()), dEr=float(dEr), dsd=float(dsd),
                    rel=float(max(dEr, dsd)), dE_eq=float(abs(E[-1] - E_ex[-1])),
                    dsd_eq=float(abs(sd[-1] - sd_ex[-1]) / sd_ex[-1]),
                    W1=e["max_t W1/sigma"], KS=e["max_t KS"], W1_eq=e["W1/sigma T*"], KS_eq=e["KS T*"])

    ks = (3, 4, 6) if rapide else K_ETUDE
    if cas.loi.dist.name == "lognorm":
        a_s = (3.0, 4.5) if rapide else A_ETUDE
    else:
        a_s = (None,)                                           # loi uniforme : pas de troncature
    res = {"grille": {}, "qmc": {}, "ic_rel": float((err.ic_E_T[1:] / err.ref.sd_T[1:]).max())}
    for var in (False, True):
        for a in a_s:
            l = []
            for k in ks:
                try:
                    l.append(mesurer(MateriauxLatents.grille(cas, k, 4.5 if a is None else a, var)))
                except ValueError as e:                                 # grille trop grossière pour la dilater
                    print(f"  {e}")
            res["grille"][(a, var)] = l
    for m in ((6,) if rapide else QMC_ETUDE):
        res["qmc"][m] = mesurer(MateriauxLatents.qmc(cas, m, graine=1))
    print("\nÉtude de quadrature (modèle complet, caractéristiques) : max_t |ΔE[T]|, max_t |ΔE[T]| / σ et "
          "max_t |Δσ[T]| / σ contre la quadrature déterministe ; max_t W1/σ et KS contre la référence (IC 95 % de la "
          f"référence sur E[T] : {res['ic_rel']:.1e} σ)")
    for (a, var), l in res["grille"].items():
        print(f"  {etiquette_grille(a, var):38s}: " + " ; ".join(
            f"k = {round(r['Q'] ** (1 / 3))} : {r['dE']:.1e} {r['dEr']:.1e} {r['dsd']:.1e} W1 {r['W1']:.1e} "
            f"KS {r['KS']:.1e}" for r in l))
    for m, r in res["qmc"].items():
        print(f"  {f'QMC 2^{m}':38s}: {r['dE']:.1e} {r['dEr']:.1e} {r['dsd']:.1e} W1 {r['W1']:.1e} KS {r['KS']:.1e}")
    return res


def etiquette_grille(a, var):
    """a = None : loi uniforme (milieux de mailles)."""
    return (f"grille, gaussienne tronquée à ±{a:g}" if a is not None else "grille, loi uniforme") + \
        (", variance 1" if var else "")


def etude_convergence(nom, dyns, t, a, variance_unite, boites, rapide):
    """Volumes finis contre caractéristiques de la même dynamique, grilles de plus en plus fines (k = 4 nuages par
    direction : l'ordre ne dépend pas du nombre de nuages) : max_t |ΔE[T]|, max_t W1/σ de T(t), distance latente
    conditionnelle W1 (max_t) ; ordres observés. Variété : le décodeur à r(N) modes seulement s'il existe (celui à
    N - 2 modes se comporte de même)."""
    mat = MateriauxLatents.grille(CAS[nom], 3 if rapide else 4, a, variance_unite)
    grilles = GRILLES[:2] if rapide else GRILLES
    if "variete_r" in dyns:
        dyns = {k: v for k, v in dyns.items() if k != "variete"}
    res = {}
    for cle, (dyn, etiquette) in dyns.items():
        s_car, Z, Zs, _ = caracteristiques(dyn, mat, t, etiquette)
        h = 1 / (len(s_car.E_u[0]) + 1)
        for boite in boites:
            l = []
            for n1, n2 in grilles:
                s = VolumesFinisNuages(n1, n2, boite=boite).transporter(dyn, mat, t, chemins=Z, equilibres=Zs)
                e = ErreursReference.contre(s_car, h)(s)
                la = latents(s, mat.poids)
                l.append(dict(n1=n1, dE=e["résumé"]["E[T(t)] Linf"], W1=e["résumé"]["max_t W1/sigma"],
                              W1_lat=float(la["W1"][1:].max()), W2_lat=float(la["W2"][1:].max()), duree=s.duree))
            pentes = {q: -float(np.polyfit(np.log([x["n1"] for x in l]), np.log([x[q] for x in l]), 1)[0])
                      for q in ("dE", "W1", "W1_lat", "W2_lat")}
            res[(cle, boite)] = dict(points=l, ordres=pentes)
            print(f"  convergence {etiquette}, boîte {boite} : " + " ; ".join(
                f"{x['n1']} x {x['n1'] * grilles[0][1] // grilles[0][0]} : ΔE {x['dE']:.1e}, W1/σ {x['W1']:.1e}, "
                f"W1 lat. {x['W1_lat']:.1e}" for x in l) + " ; ordres " + ", ".join(f"{q} {v:.2f}" for q, v in pentes.items()))
    return res


def legende(ax, d, quois, extra=(), **kw):
    """Légende compacte : la couleur dit la dynamique, le trait la méthode (caractéristiques, volumes finis) ; seules
    les dynamiques tracées avec l'une des méthodes quois sont nommées."""
    from matplotlib.lines import Line2D
    dyns = {}
    for cle, l in d["lignes"].items():
        if cle.split("|")[1] in quois:
            dyns.setdefault(cle.split("|")[0], l["dyn"])
    vf = f"volumes finis {d['n1']} x {d['n2']} ({d.get('k_vf', d['k'])}^3 nuages)"
    methodes = {"car": f"caractéristiques ({d['k']}^3 matériaux)", "commune": f"{vf}, boîte commune",
                "nuage": f"{vf}, boîte par nuage"}
    poignees = [Line2D([], [], color=COULEURS[k], lw=2, label=v) for k, v in dyns.items()]
    poignees += [Line2D([], [], color="0.4", ls=STYLES[q], lw=1.5, label=methodes[q]) for q in quois]
    ax.legend(handles=poignees + list(extra), fontsize=7, **kw)


def tracer(d, fichier, titre):
    from matplotlib.patches import Patch
    fig, ax = plt.subplots(2, 3, figsize=(18, 10))
    ax = ax.ravel()
    t = d["t"]
    ic = d["ic_E_T"]
    ax[0].fill_between(t[1:], 1e-12, ic[1:], color="0.88")
    quois = []
    for cle, l in d["lignes"].items():
        dyn, quoi = cle.split("|")
        quois += [quoi] if quoi not in quois else []
        c, st = COULEURS[dyn], STYLES[quoi]
        ax[0].semilogy(t[1:], np.maximum(l["dE_t"][1:], 1e-12), st, color=c, lw=1.5)
        ax[1].semilogy(t[1:], l["W1_t"], st, color=c, lw=1.5)
        if "latent" in l:
            ax[2].semilogy(t[1:], l["latent"]["W1"][1:], st, color=c, lw=1.5)
    ax[0].set(xlabel="$t$", ylabel="$|E[T(t)] - E_{ref}[T(t)]|$", title="Moyenne de $T(t)$ contre la référence",
              ylim=(1e-10, None))                              # légende sous les courbes
    ax[1].set(xlabel="$t$", ylabel="$W_1/\\sigma$", title="Loi de $T(t)$ contre la référence ($W_1 / \\sigma_{ref}$)")
    ax[2].set(xlabel="$t$", ylabel="$\\sum_q w_q W_1(p_q, \\delta_{z_q})$",
              title="Plan latent : distance de chaque nuage\nau Dirac exact de la même dynamique")
    legende(ax[0], d, quois, [Patch(color="0.88", label="IC 95 % de la référence")], loc="lower right")
    bas, haut = ax[1].get_ylim()
    ax[1].set_ylim(bas, haut * (haut / bas)**0.8)                      # légende au-dessus des courbes
    legende(ax[1], d, quois, loc="upper right")
    legende(ax[2], d, [q for q in quois if q != "car"], loc="upper right")

    if "quadrature" in d:
        q = d["quadrature"]
        teintes = plt.cm.Greys(np.linspace(0.45, 0.95, len(q["grille"])))
        for (cle, l), c in zip(q["grille"].items(), teintes):
            a, var = cle
            ax[3].loglog([r["Q"] for r in l], [max(r["rel"], 1e-16) for r in l], "o-" if not var else "s--", color=c,
                         ms=4, label=etiquette_grille(a, var))
        ax[3].loglog([r["Q"] for r in q["qmc"].values()], [r["rel"] for r in q["qmc"].values()], "^", color="#ec4647",
                     ms=7, label="QMC (Sobol brouillé)")
        ax[3].axhline(q["ic_rel"], color="k", ls=":", lw=1, label="IC 95 % de la référence sur E[T]")
        ax[3].set(xlabel="nombre de matériaux $Q$",
                  ylabel="max$_t$ max(|ΔE[T]|, |Δσ[T]|) / σ[T]\n(contre la quadrature exacte)",
                  title="Quadrature des matériaux latents (modèle complet)")
        ax[3].legend(fontsize=6, loc="upper right")
    else:
        ax[3].axis("off")
    if "convergence" in d:
        for (cle, boite), r in d["convergence"].items():
            n1 = [x["n1"] for x in r["points"]]
            ax[4].loglog(n1, [x["dE"] for x in r["points"]], "o" + STYLES[boite], color=COULEURS[cle], ms=5,
                         label=f"{d['lignes'][cle + '|car']['dyn']}, boîte {boite} : ordres {r['ordres']['dE']:.2f} "
                               f"(ΔE), {r['ordres']['W1_lat']:.2f} (W1 latent)")
            ax[4].loglog(n1, [x["W1_lat"] for x in r["points"]], "s" + STYLES[boite], color=COULEURS[cle], ms=5,
                         mfc="none")
        ax[4].set(xlabel="mailles $n_1$ ($n_2 = 0{,}4\\, n_1$)", ylabel="volumes finis - caractéristiques",
                  title="Convergence des volumes finis vers les caractéristiques\n"
                        "(● max_t |ΔE[T]|, □ max_t Σ_q w_q W1 dans le plan latent)")
        ax[4].legend(fontsize=7)
    else:
        ax[4].axis("off")

    ax[5].axis("off")
    b = d["bilan"]
    tab = ax[5].table(cellText=[[k, f"{v:.1e}"] for k, v in b.items()], colLabels=["source d'erreur", "max$_t$ |ΔE[T]|"],
                      loc="center", cellLoc="left", colWidths=[0.78, 0.22])
    tab.scale(1, 1.6)
    tab.set_fontsize(8)
    ax[5].set_title("Bilan d'erreur sur $E[T(t)]$")
    fig.suptitle(titre)
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


def bilan(d):
    """Budget d'erreur sur max_t |ΔE[T(t)]| : chaque source mesurée à part."""
    b = {"bruit de la référence (IC 95 %)": float(d["ic_E_T"].max())}
    if "discretisation" in d:
        b["discrétisation (discret - continu)"] = d["discretisation"]["E[T(t)] Linf (t > 0)"]
    lignes = d["lignes"]
    b["quadrature (complet aux nœuds - référence)"] = lignes["complet|car"]["ref"]["E[T(t)] Linf"]
    for cle, l in lignes.items():
        dyn, quoi = cle.split("|")
        if dyn == "complet":
            continue
        if quoi == "car":
            b[f"réduction : {l['dyn']} (apparié)"] = l["apparie"]["E[T(t)] Linf"]
        else:
            b[f"volumes finis, boîte {quoi} : {l['dyn']}"] = l["vf"]["E[T(t)] Linf"]
    return b


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Liouville en volumes finis sur la variété conditionnée.")
    p.add_argument("--cas", choices=list(CAS), required=True)
    p.add_argument("--N", type=int, default=N, help=f"noeuds intérieurs (défaut {N})")
    p.add_argument("--k", type=int, default=10,
                   help="points de la grille par direction pour les caractéristiques (défaut 10 : 1000 matériaux)")
    p.add_argument("--k-vf", type=int, default=6,
                   help="points par direction pour les volumes finis (défaut 6 : 216 nuages ; leur erreur est celle "
                        "de chaque nuage et ne dépend pas de leur nombre)")
    p.add_argument("--a", type=float, default=4.5, help="troncature de la gaussienne (conductivité, défaut 4,5)")
    p.add_argument("--variance", choices=["brute", "unite"],
                   help="grille brute ou dilatée à la variance exacte de eta (défaut : brute en conductivité, "
                        "gaussienne tronquée et normalisée ; unite en source, où les milieux sous-estiment σ de 1/(2k^2))")
    p.add_argument("--n1", type=int, default=200)
    p.add_argument("--n2", type=int, default=80)
    p.add_argument("--boite", choices=["commune", "nuage", "les_deux"], default="les_deux")
    p.add_argument("--modes", type=int, help="r du décodeur réduit (défaut : main_modes.py, resultats/modes_<cas>.npz)")
    p.add_argument("--quadrature", action="store_true", help="étude de la grille (a, k, variance) contre QMC")
    p.add_argument("--convergence", action="store_true", help="volumes finis de 50 x 20 à 400 x 160")
    p.add_argument("--rapide", action="store_true", help="essai : 27 nuages, grille 50 x 20, études réduites")
    p.add_argument("--sortie", type=Path, help="dossier des sorties (défaut : resultats ; temporaire avec --rapide)")
    p.add_argument("--figure", action="store_true", help="refait seulement la figure depuis le .npz")
    args = p.parse_args()
    nom, cas = args.cas, CAS[args.cas]
    sortie = args.sortie or (Path(tempfile.mkdtemp(prefix="liouville_variete_")) if args.rapide else RESULTATS)
    sortie.mkdir(parents=True, exist_ok=True)
    suffixe = ("_rapide" if args.rapide else "") + suffixe_maillage(args.N)
    f_npz, f_png = sortie / f"liouville_variete_{nom}{suffixe}.npz", sortie / f"liouville_variete_{nom}{suffixe}.png"
    titre = (f"{cas.titre}{'' if args.N == N else f', N = {args.N}'} — Liouville sur la variété conditionnée : "
             f"volumes finis upwind par nuage")
    if args.figure:
        tracer(np.load(f_npz, allow_pickle=True)["d"].item(), f_png, titre)
        print(f"{f_png} redessinée")
        raise SystemExit
    if avertir_maillage(args.N):
        print(avertir_maillage(args.N))
    debut = time.perf_counter()
    k, k_vf, (n1, n2) = (3, 3, (50, 20)) if args.rapide else (args.k, args.k_vf, (args.n1, args.n2))
    boites = ("commune", "nuage") if args.boite == "les_deux" else (args.boite,)
    r = args.modes
    f_modes = RESULTATS / f"modes_{nom}.npz"
    if r is None and f_modes.exists():
        res_modes = np.load(f_modes, allow_pickle=True)["d"].item()["resultats"]
        r = res_modes[args.N]["r"] if args.N in res_modes else None

    err = ErreursReference(nom, N=args.N)
    t, h = err.t, err.h
    variance_unite = (args.variance or ("brute" if cas.loi.dist.name == "lognorm" else "unite")) == "unite"
    mat = MateriauxLatents.grille(cas, k, args.a, variance_unite)
    mat_vf = MateriauxLatents.grille(cas, k_vf, args.a, variance_unite) if k_vf != k else mat
    print(f"{cas.titre} (N = {args.N}) — {appareil()} ; caractéristiques : {mat.nom}, {len(mat)} matériaux ; "
          f"volumes finis {n1} x {n2} sur {mat_vf.nom}, {len(mat_vf)} nuages, boîte(s) {', '.join(boites)} ; "
          f"décodeur réduit r = {r}")

    lignes, extrapolation = {}, {}
    complet = ModeleComplet(nom, N=args.N)
    s_complet = Caracteristiques().propager(complet, mat, t, "complet, caractéristiques")
    s_complet_vf = s_complet if mat_vf is mat else Caracteristiques().propager(complet, mat_vf, t)
    T_complet = temperature_moyenne(complet.resoudre(mat.nus, t)[0])
    lignes["complet|car"] = ligne(s_complet, err, "complet")
    pod3 = ModelePOD(nom, d_u=2, d_nu=3, N=args.N)
    dyns = dynamiques(nom, args.N, r, pod3)
    for cle, (dyn, etiquette) in dyns.items():
        s_car, Z, Zs, T_red = caracteristiques(dyn, mat, t, f"{etiquette}, caractéristiques")
        lignes[f"{cle}|car"] = ligne(s_car, err, etiquette, apparie=s_complet, h=h)
        if dyn.conditionne:
            x = extrapolation[cle] = hors_apprentissage(nom, args.N, dyn.n_app, mat, T_red, T_complet)
            print(f"  {etiquette} : {x['nombre']} nœuds hors des eta d'apprentissage (|eta| <= {x['eta_max']:.2f}), "
                  f"poids {x['poids']:.1e}, écart max_t |ΔT| d'un nœud jusqu'à {x['ecart_max']:.1e} ; contribution à "
                  f"l'écart apparié de E[T] {x['contribution']:.1e} (total {x['total']:.1e})")
        if mat_vf is not mat:                                     # caractéristiques aux nœuds des volumes finis
            s_car, Z, Zs, _ = caracteristiques(dyn, mat_vf, t, f"{etiquette}, caractéristiques ({len(mat_vf)})")
        for boite in boites:
            vf = VolumesFinisNuages(n1, n2, boite=boite)
            s = vf.transporter(dyn, mat_vf, t, chemins=Z, equilibres=Zs, nom=f"{etiquette}, {vf}")
            lignes[f"{cle}|{boite}"] = ligne(s, err, etiquette, apparie=s_complet_vf, contre_car=s_car, h=h,
                                             poids=mat_vf.poids)
            print(f"  {s.nom} : {s.duree:.0f} s")
    d = dict(t=t, ic_E_T=err.ic_E_T, ic_E_Teq=err.ic_E_Teq, N=args.N, k=k, k_vf=k_vf, a=args.a,
             variance_unite=variance_unite, n1=n1, n2=n2, r=r, materiaux=mat.nom, materiaux_vf=mat_vf.nom,
             lignes=lignes, extrapolation=extrapolation)
    if f_modes.exists():
        res_modes = np.load(f_modes, allow_pickle=True)["d"].item()["resultats"]
        if args.N in res_modes:
            d["discretisation"] = res_modes[args.N]["erreurs"]
    imprimer(lignes, "Erreurs contre la référence à 2^20 tirages (puis appariées contre le complet aux mêmes nœuds, et "
                     "volumes finis contre les caractéristiques de la même dynamique) :")
    if args.quadrature:
        d["quadrature"] = etude_quadrature(nom, args.N, err, t, args.rapide)
    if args.convergence:
        print("\nConvergence des volumes finis vers les caractéristiques de la même dynamique :")
        d["convergence"] = etude_convergence(nom, dyns, t, args.a, variance_unite, boites, args.rapide)
    d["bilan"] = bilan(d)
    print("\nBilan sur max_t |ΔE[T(t)]| :")
    for cle, v in d["bilan"].items():
        print(f"  {cle:70s} {v:.1e}")
    d["duree"] = time.perf_counter() - debut
    np.savez(f_npz, d=np.array(d, dtype=object))
    tracer(d, f_png, titre)
    print(f"\nÉcrit {f_npz} et {f_png} ({d['duree']:.0f} s)")
