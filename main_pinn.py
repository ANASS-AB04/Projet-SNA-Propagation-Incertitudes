"""Entraînement des PINN (JAX, CPU ou GPU) d'un cas : courbes de perte et erreurs de suivi au fil des itérations.

    python main_pinn.py --cas conductivite                           # transitoire et stationnaire, réglages complets
    python main_pinn.py --cas source --probleme stationnaire --rapide   # essai court sur CPU
    python main_pinn.py --cas source --figure                         # figure seule, depuis les .pkl

Réglages par défaut (reduction/pinn.py) : transitoire 4 x 64, 20 000 itérations d'Adam puis 5000 de L-BFGS,
8192 points intérieurs et 1024 par interface à chaque itération ; stationnaire 3 x 32, 5000 + 2000, 4096 et 512.
--rapide : réglages réduits pour vérifier la chaîne en quelques minutes sur CPU (pas pour les résultats).
Écrit resultats/pinn_{cas}_{probleme}.pkl (paramètres, configuration, historique) et
resultats/pinn_{cas}_entrainement.png, avec une ligne par .pkl présent (les deux problèmes peuvent être entraînés par
des tâches séparées).
"""
import argparse
import pickle
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from reduction.pinn import PINN, Config, entrainer, sauver, appareil, jax
from chaleur.cas import CAS

dossier = Path(__file__).resolve().parent / "resultats"
DEFAUTS = {
    "transitoire": dict(largeur=64, profondeur=4, adam=20000, lbfgs=5000, points=8192, points_interface=1024),
    "stationnaire": dict(largeur=32, profondeur=3, adam=5000, lbfgs=2000, points=4096, points_interface=512),
}
RAPIDE = dict(adam=1500, lbfgs=300, points=1536, points_interface=128, suivi=50, materiaux_validation=16)


def tracer(historiques, fichier, titre):
    """Une ligne par problème : pertes, erreurs de suivi (avec le majorant sqrt(perte)) et taux d'apprentissage."""
    fig, ax = plt.subplots(len(historiques), 3, figsize=(15, 4.2 * len(historiques)), squeeze=False)
    for ligne, (probleme, (h, cfg)) in zip(ax, historiques.items()):
        it = np.asarray(h["iteration"])
        a = ligne[0]
        a.semilogy(it, h["perte"], lw=1, label="perte (lot courant)")
        a.semilogy(it, h["perte_int"], lw=0.8, label="terme intérieur $\\|r\\|^2$")
        a.semilogy(it, h["perte_if"], lw=0.8, label="terme d'interface $J_i^2$")
        a.semilogy(it, h["perte_val"], "k--", lw=1, label="perte sur un jeu neuf (fixe)")
        a.set(xlabel="itération", ylabel="perte", title=f"{probleme} ({cfg['profondeur']} x {cfg['largeur']}, "
              f"{cfg['points']} + {2 * cfg['points_interface']} points) : perte $\\approx E[\\eta^2]$")

        b = ligne[1]
        borne = np.sqrt(h["perte_val"]) / (1 if probleme == "transitoire" else np.pi)
        nom_e = "$\\sup_t \\|e(t)\\|_{L^2}$" if probleme == "transitoire" else "$\\|e\\|_{L^2}$"
        b.semilogy(it, h["e_L2"], lw=1.2, label=f"{nom_e} (RMS sur les matériaux)")
        b.semilogy(it, borne, "k--", lw=1, label="majorant estimé " + ("$\\sqrt{E[\\eta^2]}$" if probleme == "transitoire"
                                                                       else "$\\sqrt{E[\\eta^{*2}]}/\\pi$"))
        b.semilogy(it, h["e_rel_moy"], lw=1, label="erreur relative $L^2$ moyenne")
        b.semilogy(it, h["e_rel_max"], lw=1, label="erreur relative $L^2$ max")
        b.semilogy(it, h["e_T_max"], lw=1, label="$|T_\\theta - T|$ max" + (" sur $t$" if probleme == "transitoire" else ""))
        b.set(xlabel="itération", ylabel="erreur",
              title=f"erreurs de suivi ({cfg['materiaux_validation']} matériaux, problème continu)")

        c = ligne[2]
        c.semilogy(it, h["lr"], lw=1)
        c.set(xlabel="itération", ylabel="pas", title="taux d'Adam, puis pas de L-BFGS (recherche linéaire)")
        for a_ in ligne:
            if cfg["lbfgs"] > 0:
                a_.axvline(cfg["adam"], color="0.5", ls=":", lw=1)
            a_.grid(alpha=0.3, which="both", lw=0.4)
        a.legend(fontsize=8)
        b.legend(fontsize=8)
    fig.suptitle(titre + " — Adam puis L-BFGS (pointillés)")
    fig.tight_layout()
    fig.savefig(fichier, dpi=150)


def historiques_enregistres(cas):
    """Historique et configuration de chaque PINN enregistré du cas."""
    h = {}
    for probleme in DEFAUTS:
        f = dossier / f"pinn_{cas}_{probleme}.pkl"
        if f.exists():
            with open(f, "rb") as fh:
                d = pickle.load(fh)
            h[probleme] = (d["historique"], d["config"])
    return h


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Entraînement des PINN d'un cas.")
    p.add_argument("--cas", choices=list(CAS), required=True)
    p.add_argument("--probleme", choices=["transitoire", "stationnaire", "les_deux"], default="les_deux")
    p.add_argument("--rapide", action="store_true", help="réglages réduits (essai de la chaîne sur CPU)")
    p.add_argument("--figure", action="store_true", help="refait seulement la figure depuis les .pkl existants")
    for f in fields(Config):
        if f.name != "probleme":
            if f.type in ("bool", bool):
                p.add_argument("--" + f.name.replace("_", "-"), action="store_true", default=None)
            else:
                p.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=None)
    args = p.parse_args()
    print(f"JAX {jax.__version__}, {appareil()}")

    problemes = [] if args.figure else ["transitoire", "stationnaire"] if args.probleme == "les_deux" else [args.probleme]
    dossier.mkdir(exist_ok=True)
    for probleme in problemes:
        reglages = {**DEFAUTS[probleme], **(RAPIDE if args.rapide else {})}
        reglages.update({f.name: getattr(args, f.name) for f in fields(Config)
                         if f.name != "probleme" and getattr(args, f.name) is not None})
        cfg = Config(probleme=probleme, **reglages)
        pinn = PINN(args.cas, cfg)
        print(f"\n{CAS[args.cas].titre} — PINN {probleme} : {cfg.profondeur} x {cfg.largeur}, Adam {cfg.adam} + "
              f"L-BFGS {cfg.lbfgs}, {cfg.points} + {2 * cfg.points_interface} points par itération, "
              f"{'float32' if cfg.float32 else 'float64'}")
        debut = time.perf_counter()
        params, hist = entrainer(pinn)
        print(f"  {time.perf_counter() - debut:.0f} s")
        sauver(dossier / f"pinn_{args.cas}_{probleme}.pkl", pinn, params, hist)
    historiques = historiques_enregistres(args.cas)
    if not historiques:
        raise SystemExit(f"aucun resultats/pinn_{args.cas}_*.pkl : entraîner d'abord")
    tracer(historiques, dossier / f"pinn_{args.cas}_entrainement.png", CAS[args.cas].titre)
    print(f"Figure : {dossier / f'pinn_{args.cas}_entrainement.png'} ({', '.join(historiques)})")
    plt.show()
