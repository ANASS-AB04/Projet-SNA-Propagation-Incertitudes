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

## Liouville réduite : POD ou PINN

Support d'Iollo, p. 2–3 : pour des matériaux ν_q de poids w_q, la loi de l'état réduit est transportée par
∂_t p_q + ∇_z·(f(z, ν_q) p_q) = 0, et μ_t ≈ Σ_q w_q p_q. `main_liouville.py` le fait avec la POD (volumes finis upwind,
20 matériaux). `reduction/liouville.py` reprend son algorithme en classes (identique au bit près, et en JAX) et y ajoute
le PINN :

| Dynamique latente ż = f(z, ν) | Plan latent (d_u = 2) | f |
|---|---|---|
| `GalerkinPOD` | POD du modèle complet | Galerkin (intrusif), matériau réduit ν̃ = D(E(ν)) |
| `InferenceOperateurs` | POD des clichés du PINN | Â(ν) z + ĉ(ν), affine en ν, ajustée par moindres carrés sur z et ż = Vᵀ ∂_t u_θ (dérivée exacte du PINN par `jax.jvp`) : inférence d'opérateurs (Peherstorfer et Willcox, 2016), sans aucune simulation du modèle complet |

Le transport se fait par les caractéristiques (exactes : l'état initial étant fixé, chaque loi conditionnelle reste un
Dirac, p. 3 du support) ou par volumes finis. Les matériaux sont 2^8 nœuds QMC (Sobol brouillé, Owen 1997 ; poids 1/Q),
les mêmes pour toutes les variantes, ce qui sépare les erreurs : quadrature, réduction du matériau, POD et Galerkin,
dynamique apprise, volumes finis. Erreurs contre la référence à 2^20 tirages : E et σ de T(t) (L∞, L²), E[u] et σ[u]
en (x, t), lois de T(t) et de T* (W1/σ, W2/σ, KS) ; puis contre le complet aux mêmes nœuds (écarts appariés, sans
l'erreur de quadrature).

| Q = 2^8, volumes finis 200 × 80 | conductivité : max_t \|ΔE[T(t)]\| | max_t W1/σ | source : max_t \|ΔE[T(t)]\| | max_t W1/σ |
|---|---|---|---|---|
| IC à 95 % de la référence | 1e-4 | | 3e-5 | |
| complet, caractéristiques (quadrature seule) | 6.6e-5 | 0.026 | 1.7e-5 | 0.052 |
| POD, caractéristiques | 1.2e-3 | 0.041 | 7.4e-4 | 0.086 |
| POD, volumes finis | 1.4e-3 | 0.19 | 1.8e-3 | 4.2 |
| PINN, caractéristiques | 1.2e-4 | 0.030 | 6.5e-5 | 0.053 |
| PINN → POD + dynamique apprise, caractéristiques | 1.1e-3 | 0.053 | 7.5e-4 | 0.084 |
| PINN → POD + dynamique apprise, volumes finis | 1.9e-3 | 0.18 | 1.9e-3 | 4.2 |

- **Le PINN, en caractéristiques, est le meilleur de ces réduits**, d'un ordre de grandeur sur E[T(t)] (la variété
  conditionnée, section suivante, fait mieux). Sur les lois, il est au
  plancher de la quadrature, comme le complet aux mêmes nœuds. Pour T*, ce plancher (W1/σ ≈ 0.03 en moyenne sur
  10 brouillages) est 2.5 à 3 fois plus bas qu'avec 2^8 tirages Monte Carlo (≈ 0.08).
- **La dynamique apprise sur le PINN ferme presque aussi bien que Galerkin.** Son résidu sur ż vaut 2.6e-2
  (conductivité) et 1.9e-3 (source) sur les nœuds QMC, jamais vus, comme à l'apprentissage ; Â(ν_q) est stable.
  L'erreur vient surtout des 2 modes : en conductivité, max_t |ΔT| vaut en moyenne 2.0e-3 pour la projection du PINN et
  2.5e-3 avec la dynamique apprise (POD : 2.0e-3 et 2.1e-3 avec Galerkin). En conductivité, E[T*] est 16 fois plus
  juste qu'avec la POD (|ΔE[T*]| = 2.1e-5 contre 3.4e-4, dont 1.5e-4 dus à la réduction du matériau, que la dynamique
  apprise évite en prenant ν entier).
- **Les volumes finis convergent à l'ordre 1 vers les caractéristiques de la même dynamique** (0.96 et 0.97), mais leur
  diffusion numérique domine les lois aux premiers instants, surtout en source, où σ[T(t)] croît lentement depuis 0
  (2.7e-3 à t = 0.02, contre 1.7e-2 en volumes finis). Ils coûtent 70 à 130 s, contre 1 s pour les caractéristiques.
  Avec un état initial fixé, les caractéristiques sont exactes et bien moins chères.

Figures : `resultats/liouville_pinn_{conductivite,source}.png` (écarts selon t, quantiles de T*, nuages latents à t = 1).

## Variété conditionnée par le matériau et Galerkin sur la variété

Encodeur-décodeur **non linéaire** à d_u = 2, puis Galerkin dans l'espace latent. Un autoencodeur, même non linéaire,
ne bat pas la POD à d_u = 2 : u dépend de (t, ν₁, ν₂, ν₃), il manque une dimension, pas de la courbure. Le matériau
étant connu pour chaque nuage de la Liouville (les nœuds ν_q), on le donne au décodeur :

    z = Vᵀ(u − ū)                          la POD : même plan latent, même z₀ pour tous les matériaux
    D(z; ν) = ū + V z + V̄ N_θ(z, p(ν))     V̄ : les 48 autres modes POD ; N_θ : perceptron tanh, nul au départ
    ż = J⁺ f_ν(D(z; ν)),  J = ∂_z D       Galerkin sur la variété (Lee et Carlberg, 2020)

E(D(z; ν)) = z et JᵀJ ≥ I par construction. La Galerkin garde le flot de gradient (énergie décroissante, équilibres
stables) et admet une borne a posteriori, ‖e(t)‖² + ∫‖e‖²_E ≤ ‖e(0)‖² + ∫‖r‖²_E*, avec r = (I − JJ⁺) f_ν(D(z)). Cette
borne, évaluée sur la solution projetée, sert de perte (norme d'énergie + résidu, sans poids réglés ; variantes `l2` et
`energie` pour comparer). Entraînement sur les trajectoires exactes du modèle complet (400 matériaux), Adam puis L-BFGS,
≈ 12 min sur un tiers de nœud PlaFRIM (`plafrim/variete.sbatch`).

| d_u = 2, 100 matériaux de test | conductivité : Galerkin, moy. / max | max_t \|ΔT\| moyen | source : Galerkin, moy. / max | max_t \|ΔT\| moyen |
|---|---|---|---|---|
| POD (d_ν = 2) + Galerkin | 2.2e-2 / 2.2e-1 | 2.2e-3 | 1.2e-2 / 4.5e-2 | 7.9e-4 |
| variété (perte complète) + Galerkin | 3.3e-4 / 2.0e-2 | 8.7e-5 | 3.4e-5 / 2.4e-4 | 2.0e-5 |

| Liouville, Q = 2^8, caractéristiques | conductivité : max_t \|ΔE[T(t)]\| | écart apparié au complet | source : max_t \|ΔE[T(t)]\| | écart apparié |
|---|---|---|---|---|
| complet (quadrature seule) | 6.6e-5 | | 1.7e-5 | |
| POD (d_ν = 2) + Galerkin | 1.2e-3 | 1.3e-3 | 7.4e-4 | 7.4e-4 |
| PINN | 1.2e-4 | 1.5e-4 | 6.5e-5 | 6.1e-5 |
| variété (perte complète) + Galerkin | 5.6e-5 | 2.5e-5 | 2.0e-5 | 2.0e-5 |

- **L'erreur de Galerkin baisse de 68 fois (conductivité) et 330 fois (source) en moyenne.** La fermeture tient :
  Galerkin reste à 8 % et 1 % de l'erreur de projection. La borne a posteriori est vraie pour chaque matériau de test
  et à chaque instant, avec une efficacité ≤ 5.
- **La Liouville atteint le plancher de quadrature dans les deux cas** et fait mieux que le PINN : 6 et 3 fois plus près
  du complet sur E[T(t)], 7 et 30 fois sur W1/σ. Le gain vient du décodeur : la POD à ν entier (variété plate) n'en
  apporte aucun.
- **Reste un matériau** de la queue de la loi en conductivité, k = (2.43, 0.53, 1.84) : 2 % (22 % avec la POD), une
  limite de représentation (projection : 1.9 %).

Note détaillée (mesures préliminaires, choix, calculs, tests, résultats, références) :
[docs/reduction_non_lineaire.md](docs/reduction_non_lineaire.md). Explications diapositive par diapositive, calculs
compris : [docs/reduction_non_lineaire_explications.md](docs/reduction_non_lineaire_explications.md). Présentation :
[presentation/reduction_non_lineaire.pdf](presentation/reduction_non_lineaire.pdf) (figures :
`python3 presentation/figures_variete.py` après `main_variete.py`, puis `pdflatex reduction_non_lineaire.tex` deux fois
dans `presentation/`). Figures de synthèse : `resultats/variete_{conductivite,source}.png`.

## Liouville en volumes finis sur la variété, nombre de modes, maillages, coûts

- **Nombre de modes.** Le seuil est le bruit mesuré des clichés : tolérance du BDF et erreur de discrétisation contre
  le problème continu, 60 à 3500 fois plus grande. On garde le plus petit ordre dont la troncature passe sous ce
  bruit (critère d'énergie, Weyl, angles de Wedin) : le décodeur corrige r = 14, 19, 23 modes en conductivité pour
  N + 1 = 51, 75, 102, et r = 2 en source. Contre le continu, il vaut celui qui corrige tout le complément (48 modes),
  à 3 % près : le reste n'est que du bruit.
- **Maillages.** N + 1 = 75 et 102 mailles, pour que les interfaces 1/3 et 2/3 tombent sur des nœuds (`--N` dans
  `main.py`, `main_reference.py`, `main_variete.py`, `main_liouville_variete.py`). À N = 50, l'erreur de
  discrétisation (1.5e-4 sur E[T(t)]) dépasse l'IC de la référence. Les références 2^20 à N = 74 et 101 restent à
  calculer sur PlaFRIM.
- **Matériaux latents.** Grille k³ de η = p(ν). En conductivité : gaussienne tronquée à ±4.5 et normalisée, k = 10
  (règle des trapèzes, moments à 2e-8). En source : la loi uniforme exacte, sur des milieux dilatés à la variance 1
  (moments exacts). Sur la loi de T, la grille est 10 fois moins juste que le QMC en conductivité.
- **Volumes finis upwind par nuage.** Chaque nuage est transporté par la Galerkin sur la variété, puis décodé avec
  son matériau. Les ordres sont 1 sur les moments et 1/2 en Wasserstein, comme le prévoit la théorie. Leur erreur à
  200 × 80 (≈ 2e-3) est la même pour la POD et pour la variété : 100 fois l'erreur de réduction, qu'on ne voit que
  par les caractéristiques.
- **Coûts.** Le complet exact coûte 0.5 ms par matériau à N = 50. Sans hyper-réduction, la Galerkin sur la variété
  coûte O(N r) par évaluation et ne bat le meilleur complet qu'en source, au-delà de N ≈ 200. Le gain vient de la
  quadrature : 10³ nœuds au lieu de 2^20 tirages, pour le complet comme pour le réduit.

| N = 50, max_t \|ΔE[T(t)]\| | conductivité | source |
|---|---|---|
| IC de la référence | 9.7e-5 | 2.8e-5 |
| discrétisation (contre le continu) | 1.5e-4 | 1.5e-4 |
| réduction : POD / variété à r modes (caractéristiques, apparié au complet) | 1.9e-3 / 2.3e-5 | 7.4e-4 / 1.6e-5 |
| volumes finis 200 × 80 (contre les caractéristiques) | 1.9e-3 à 2.3e-3 | 1.8e-3 |

Note détaillée (choix, calculs, tests, résultats, références) : [docs/liouville_variete.md](docs/liouville_variete.md).
Présentation : [presentation/liouville_variete.pdf](presentation/liouville_variete.pdf) (figures :
`python3 presentation/figures_liouville_variete.py` après `main_modes.py`, `main_liouville_variete.py` et
`main_vitesses.py`, puis `pdflatex liouville_variete.tex` deux fois dans `presentation/`). Figures de synthèse :
`resultats/{modes,liouville_variete,vitesses}_{conductivite,source}.png`.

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
    python3 validation/valid_liouville.py    # Liouville réduite : algorithme de main_liouville.py au bit près, ordre 1, inférence (~4 min)
    python3 main_liouville_pinn.py --cas source --convergence     # Liouville réduite, POD et PINN, contre la référence (3 à 5 min)
    python3 validation/valid_variete.py      # variété conditionnée : POD retrouvée, Galerkin, pertes, borne a posteriori (~1 min)
    python3 main_variete.py --cas source     # variété + Galerkin : entraîne (≈ 12 min par perte ; --rapide : essai) ou charge, puis évalue
    python3 presentation/figures_variete.py  # figures de la présentation sur la variété (≈ 10 s, après main_variete.py)
    python3 main.py --N 74                   # Monte Carlo de production à N + 1 = 75 mailles (fichiers suffixés _N74)
    python3 main_modes.py                    # nombre de modes au seuil du bruit, erreur de discrétisation (--decodeurs : r modes contre 48)
    python3 main_variete.py --cas conductivite --modes 14 --pertes complete   # décodeur à r modes (≈ 20 min)
    python3 validation/valid_liouville_variete.py   # grille, volumes finis par nuage au bit près, ordres, produit A·D (≈ 15 s)
    python3 main_liouville_variete.py --cas source --quadrature --convergence   # Liouville sur la variété (≈ 40 min ; conductivité ≈ 55 min)
    python3 main_vitesses.py                 # coûts hors ligne et en ligne, seuil de rentabilité
    python3 presentation/figures_liouville_variete.py   # figures de la présentation (après les trois scripts précédents)

Les figures et les trajectoires (`.npz`, non versionnées) sont écrites dans `resultats/`, les PINN entraînés dans
`resultats/pinn_<cas>_<problème>.pkl`, les décodeurs de la variété dans `resultats/variete_<cas>_<perte>.pkl`.
`--figure` refait les figures de `main_reference.py`, `main_pinn.py`, `main_comparaison.py`, `main_liouville_pinn.py`,
`main_variete.py`, `main_modes.py`, `main_liouville_variete.py` et `main_vitesses.py` depuis ces fichiers, sans
recalcul. Aux autres maillages, les fichiers sont suffixés `_N74`, `_N101` ; les décodeurs à r modes, `_r14`, `_r2`.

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
        modeles.py       choix POD ou PINN (ou complet) : interface commune
        liouville.py     Liouville réduite : matériaux QMC ou en grille, dynamiques latentes (Galerkin, opérateurs
                         appris sur le PINN), caractéristiques, volumes finis (boîte commune ou par nuage), erreurs
        variete.py       encodeur-décodeur conditionné par le matériau, perte (borne a posteriori), Galerkin sur la
                         variété ; produit A·D tridiagonal
        affichage.py     figure de synthèse du modèle réduit
    validation/
        valid_*.py       vérification du code : solutions et espérances exactes
        verif_*.py       vérification de la solution sur les cas de production
        references.py    références exactes (affinité, Gauss-Hermite) indépendantes du Monte Carlo
        solutions_exactes.py  problème continu : équilibre exact, série exacte (source), différences finies fines
    plafrim/             installation de JAX (CPU ou GPU), vérification, scripts de soumission Slurm
    docs/                notes détaillées : modèles réduits linéaire et non linéaire, Liouville sur la variété,
                         vérification et validation
    presentation/        présentations Beamer et scripts de leurs figures
    main.py              étude Monte Carlo des deux cas
    main_reduction.py    modèle réduit linéaire des deux cas
    main_reference.py    Monte Carlo de référence (2^20 tirages) et convergence
    main_pinn.py         entraînement des PINN et courbes de perte
    main_comparaison.py  POD / PINN contre le modèle complet et le problème continu
    main_liouville.py    Liouville en volumes finis avec la POD (20 matériaux)
    main_liouville_pinn.py  Liouville réduite avec la POD ou le PINN, contre le Monte Carlo de référence
    main_variete.py      variété conditionnée + Galerkin, contre la POD, le PINN et la référence
    main_modes.py        nombre de modes au seuil du bruit mesuré, erreur de discrétisation contre le continu
    main_liouville_variete.py  Liouville en volumes finis par nuage sur la variété, grille de matériaux, bilan d'erreur
    main_vitesses.py     coûts hors ligne et en ligne, seuil de rentabilité de la réduction
    visualiser.py        figures du régime transitoire

## Références

- Iollo, *Réduction d'incertitude par l'équation de Liouville* (support de cours, non inclus dans le dépôt).
- Peherstorfer, Willcox, *Data-driven operator inference for nonintrusive projection-based model reduction*,
  Computer Methods in Applied Mechanics and Engineering 306 (2016), 196–215.
- Owen, *Scrambled net variance for integrals of smooth functions*, Annals of Statistics 25 (1997), 1541–1562.
- Lee, Carlberg, *Model reduction of dynamical systems on nonlinear manifolds using deep convolutional autoencoders*,
  Journal of Computational Physics 404 (2020), 108973. Les autres références de la variété sont dans
  [docs/reduction_non_lineaire.md](docs/reduction_non_lineaire.md), celles de la Liouville sur la variété (upwind,
  seuils de bruit, quadrature, coûts) dans [docs/liouville_variete.md](docs/liouville_variete.md).
