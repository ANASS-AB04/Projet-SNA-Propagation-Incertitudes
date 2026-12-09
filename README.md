# Propagation d'incertitude pour l'équation de la chaleur 1D

Équation de la chaleur 1D à données aléatoires :

    du/dt = d/dx( k(x; ν) du/dx ) + f(x; ν)   sur ]0, 1[,   u(0) = u(1) = 0,   u(x, 0) = sin(πx)

Deux cas sont traités **séparément**, avec une seule donnée aléatoire à la fois :

| Cas | Donnée aléatoire | Donnée fixée |
|---|---|---|
| Conductivité aléatoire | k = k_m sur la zone m, k_m ~ LogN(0, 0.3²) | f = 1 |
| Source aléatoire | f = s_m sur la zone m, s_m ~ U(0.5, 1.5) | k = 1 |

Discrétisation par différences finies conservatives, intégration en temps par BDF, puis propagation
de l'incertitude par Monte Carlo (une résolution déterministe par tirage de ν). Les trajectoires
sauvées servent de point de départ à la réduction par l'équation de Liouville (partie 2).

## Partie 2 : modèle réduit

Schéma du support : encodeur-décodeur de l'état u ↔ z_u ∈ R^{d_u}, encodeur du matériau ν → η ∈ R^{d_ν},
dynamique latente dz_u/dt = f(z_u, η). Première version, entièrement **linéaire** (référence pour les
encodeurs-décodeurs non linéaires à venir) :

| Brique | Choix linéaire |
|---|---|
| État | POD : z_u = Vᵀ(u − ū), u ≈ ū + V z_u |
| Matériau | sous-espace actif de l'équilibre en φ(ν) = log k ou s : η = Wᵀ(φ(ν) − φ̄) (une ACP de ν ne réduit rien : les ν_m sont iid) |
| Dynamique | Galerkin : f(z, η) = Vᵀ A(ν̃) V z + Vᵀ(A(ν̃) ū + b(ν̃)), ν̃ = φ⁻¹(φ̄ + Wη), intégrée exactement |

Apprentissage sur 400 matériaux, test sur 100 matériaux non vus ; l'erreur est séparée en projection de l'état,
fermeture de la dynamique latente et réduction du matériau.

Explications détaillées (motivations, méthode, tests, résultats) : [docs/reduction_lineaire.md](docs/reduction_lineaire.md).
Présentation : [presentation/reduction_lineaire.pdf](presentation/reduction_lineaire.pdf)
(figures : `python3 presentation/figures.py`, puis `pdflatex reduction_lineaire.tex` deux fois dans `presentation/`).

## Vérification et validation (parties 1 et 2)

Vérification du code (`validation/valid_*.py` : solutions et espérances exactes) puis vérification de la solution sur
les cas de production (`validation/verif_*.py`). On mesure les erreurs d'espace et de temps, on confronte le Monte Carlo
à des références exactes (affinité en source, Gauss-Hermite en conductivité) et on mesure le biais du réduit dans la
propagation d'incertitude. Bilan d'erreur sur E[T*] : le Monte Carlo à 500 tirages domine, à ≈ 1.5e-3 ; l'espace et
le temps sont 45 à 3000 fois plus petits. L'observable est T = h Σ u_i ≈ ∫u (trapèzes) : l'ancienne moyenne des nœuds,
qui surestimait ∫u de 2 %, a été corrigée (`chaleur.cas.temperature_moyenne`).

Note : [docs/validation.md](docs/validation.md). Présentation : [presentation/validation.pdf](presentation/validation.pdf)
(figures : `python3 presentation/figures_validation.py` après les trois scripts `verif_*`, puis `pdflatex validation.tex`
deux fois dans `presentation/`).

## Référence Monte Carlo, PINN (JAX) et choix POD / PINN

- **Monte Carlo de référence** (`main_reference.py`) : 2^20 tirages par cas, modèle complet en JAX (même maillage,
  intégration exacte en temps par exponentielle de matrice, float64, CPU ou GPU). La référence est elle-même validée
  contre les valeurs exactes (affinité, Gauss-Hermite), et la convergence du Monte Carlo vers elle (n = 2^6 à 2^16,
  20 répétitions) est comparée aux prédictions asymptotiques : TCL pour les moments, pont brownien pour W1 et KS.
- **PINN** (`main_pinn.py`, `reduction/pinn.py`) : un réseau u_θ(x, t; ν) pour tous les matériaux, appris sur l'EDP
  seule (aucune simulation). Condition initiale, bords et continuité aux interfaces exacts par construction ; sauts de
  flux dans la perte ; poids de la perte tirés de l'estimation d'énergie, si bien que la perte majore l'erreur
  (en moyenne sur ν). Courbes de perte et erreurs de suivi contre le problème continu.
- **Choix POD / PINN** (`reduction/modeles.py`, `main_comparaison.py`) : même interface `trajectoires(nus, t)` /
  `equilibres(nus)`. Comparaison au modèle complet (appariée, sur les tirages de la référence) et au problème continu
  (équilibre exact, série exacte en source) : erreurs L∞ et L² des champs et des statistiques, distances W1
  (Kantorovich-Rubinstein), W2 et Kolmogorov-Smirnov des lois de T.
- **PlaFRIM** : les calculs longs se lancent sur PlaFRIM, en tâches parallèles d'un nœud chacune. Cluster de
  formation : nœuds CPU de 24 cœurs (ses GPU K40m sont trop anciens pour JAX) ; PlaFRIM principal : GPU A100.
  Installation, vérification et soumission dans [plafrim/README.md](plafrim/README.md).

## Installation

    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt     # CPU ; sur PlaFRIM : plafrim/installer.sh

JAX récent impose numpy ≥ 2.2 et scipy ≥ 1.15 : un venv autonome évite les conflits avec les paquets du système.

## Utilisation

    python3 main.py                          # Monte Carlo pour les deux cas (~40 s)
    python3 visualiser.py [conductivite|source]   # régime transitoire, à partir des résultats de main.py
    python3 validation/valid_solveur.py      # ordre 2 en espace sur des solutions exactes
    python3 validation/valid_monte_carlo.py  # Monte Carlo contre des espérances exactes
    python3 main_reduction.py                # modèle réduit linéaire, les deux cas (~5 s, après main.py)
    python3 validation/valid_reduction_lineaire.py   # propriétés exactes de la réduction linéaire
    python3 validation/verif_solveur.py      # erreurs d'espace et de temps sur les cas de production (~10 s, après main.py)
    python3 validation/verif_monte_carlo.py  # Monte Carlo contre références exactes : 1/sqrt(n), couverture de l'IC (~2 min)
    python3 validation/verif_reduction.py    # réduit dans la propagation d'incertitude : biais, apprentissage (~20 s)
    python3 presentation/figures_validation.py   # figures de la note et de la présentation de validation
    python3 validation/valid_pinn.py         # code JAX : modèle complet, références continues, métriques, PINN (~1 min)
    python3 main_reference.py                # Monte Carlo de référence 2^20 et convergence (≈ 20 min par cas sur CPU 8 cœurs)
    python3 main_pinn.py --cas source        # PINN transitoire et stationnaire (≈ 25 min sur un nœud de 24 cœurs ; --rapide : essai)
    python3 main_comparaison.py --cas source --methode les_deux   # POD et PINN contre complet et continu (≈ 30 min ; --n 14 : essai)

Les figures et les trajectoires (`.npz`, non versionnées) sont écrites dans `resultats/`, les PINN entraînés dans
`resultats/pinn_<cas>_<problème>.pkl`. `--figure` refait les figures de `main_reference.py`, `main_pinn.py` et
`main_comparaison.py` depuis ces fichiers, sans recalcul.

## Structure

    chaleur/
        cas.py           les deux cas (conductivité OU source) : données, lois, variable φ(ν)
        modele.py        maillage et opérateur discret A(ν) u + b(ν)
        solveurs.py      régime transitoire (BDF) et équilibre
        monte_carlo.py   tirages, résolutions, statistiques
        solveurs_jax.py  modèle complet en JAX, par lots (CPU ou GPU), exact en temps
        metriques.py     erreurs L2 / Linf, distances W1, W2, KS entre lois
        affichage.py     figures
    reduction/
        lineaire.py      POD, sous-espace actif, dynamique latente de Galerkin
        pinn.py          PINN paramétriques (JAX, optax) : ansatz, perte en énergie, entraînement
        modeles.py       choix POD ou PINN : interface commune
        affichage.py     figure de synthèse du modèle réduit
    validation/
        valid_*.py       vérification du code : solutions et espérances exactes
        verif_*.py       vérification de la solution sur les cas de production
        references.py    références exactes (affinité, Gauss-Hermite) indépendantes du Monte Carlo
        solutions_exactes.py  problème continu : équilibre exact, série exacte (source), différences finies fines
    plafrim/             installation de JAX (CPU ou GPU), vérification, scripts de soumission Slurm
    docs/                notes détaillées : modèle réduit linéaire, vérification et validation
    presentation/        présentations Beamer et scripts de leurs figures
    main.py              étude Monte Carlo des deux cas
    main_reduction.py    modèle réduit linéaire des deux cas
    main_reference.py    Monte Carlo de référence (2^20 tirages) et convergence
    main_pinn.py         entraînement des PINN et courbes de perte
    main_comparaison.py  POD / PINN contre le modèle complet et le problème continu
    visualiser.py        figures du régime transitoire

## Référence

Iollo, *Réduction d'incertitude par l'équation de Liouville* (support de cours, non inclus dans le dépôt).
