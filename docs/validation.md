# Vérification et validation : solveur, Monte Carlo, modèle réduit linéaire

*Parties 1 et 2 du projet (la Liouville n'est pas traitée ici) : équation de la chaleur 1D à conductivité **ou** source
aléatoire.*

Cette note dit jusqu'où on peut faire confiance aux chiffres produits par `main.py` (Monte Carlo) et `main_reduction.py`
(modèle réduit linéaire). Elle chiffre chaque source d'erreur sur l'observable $T$ et les compare entre elles.
La présentation associée est [`presentation/validation.pdf`](../presentation/validation.pdf).

| Script | Ce qu'il vérifie | Durée |
|---|---|---|
| [`validation/valid_solveur.py`](../validation/valid_solveur.py) | code : solutions exactes, ordre 2 | 1 s |
| [`validation/valid_monte_carlo.py`](../validation/valid_monte_carlo.py) | code : espérances exactes sur des cas jouets | 10 s |
| [`validation/valid_reduction_lineaire.py`](../validation/valid_reduction_lineaire.py) | code : propriétés exactes de la réduction | 3 s |
| [`validation/verif_solveur.py`](../validation/verif_solveur.py) | **solution** : erreurs d'espace et de temps sur les cas de production | 10 s |
| [`validation/verif_monte_carlo.py`](../validation/verif_monte_carlo.py) | **solution** : Monte Carlo de production contre des références exactes | 2 min |
| [`validation/verif_reduction.py`](../validation/verif_reduction.py) | **solution** : le réduit dans la boucle de propagation d'incertitude | 20 s |

Les références exactes (affinité, Gauss–Hermite) sont dans [`validation/references.py`](../validation/references.py).
Chaque script s'arrête sur un `assert` si un résultat sort de sa tolérance. Tous passent.

---

## 1. Vocabulaire

On reprend la distinction d'Oberkampf et Roy (2010) :

- **Vérification du code** : le programme résout-il bien les équations écrites ? On le teste sur des cas dont la
  solution est connue, en vérifiant l'ordre de convergence (§2).
- **Vérification de la solution** : sur les calculs de production, quelle est l'erreur numérique ? On mesure ici
  l'erreur d'espace, de temps, de Monte Carlo et de réduction (§3 à §6).
- **Validation** : le modèle représente-t-il la réalité ? Il n'y a pas de données expérimentales dans ce projet. La
  validation se limite donc à des **références indépendantes** (espérances exactes, quadrature) et à la comparaison du
  réduit au modèle complet. La pertinence physique des lois choisies pour $k$ et $f$ n'est pas testée.

Tout est fait **par cas** : conductivité $k_m \sim \mathrm{LogN}(0, 0.3^2)$ avec $f = 1$, **ou** source
$s_m \sim \mathcal U(0.5, 1.5)$ avec $k = 1$. Il y a $M = 3$ zones et $N = 50$ nœuds intérieurs.

L'observable est celle de `main.py` : $T = h\sum_i u_i \approx \int_0^1 u\,dx$, avec $h = 1/(N+1)$ (formule des trapèzes,
`chaleur.cas.temperature_moyenne`). $T^*$ désigne sa valeur à l'équilibre. Jusqu'au 9 décembre 2026, $T$ était la
moyenne des nœuds, biaisée de +2 % : le §3.2 décrit ce biais et sa correction.

## 2. Vérification du code (rappel des scripts existants)

Les solutions exactes et manufacturées servent à mesurer l'ordre du schéma (Roache, 2002).

| Test | Résultat |
|---|---|
| Transitoire $k = 0.8$, $u = e^{-k\pi^2 t}\sin\pi x$ | ordre 1.997 |
| Manufacturé, $k = 1 + x$, $u = \sin \pi x$ | ordre 2.001 |
| Bicouche $k = (1, 5)$, interface sur un nœud | exact : $4\cdot10^{-16}$ (équilibre), $6\cdot10^{-15}$ (transitoire à $t = 5$) |
| Monte Carlo, 4 cas jouets à espérance exacte | dans l'IC à 95 % ; EQM en $n^{-0.93}$ (attendu : $n^{-1}$) |
| Réduction : POD, Eckart–Young, gradient, Galerkin complet, intégration exacte | $10^{-15}$ à $10^{-9}$ (tolérance du BDF) |

Figures : `resultats/valid_solveur.png`, `resultats/valid_monte_carlo.png`, `resultats/valid_reduction_lineaire.png`.
Le détail de la réduction est dans la note [`reduction_lineaire.md`](reduction_lineaire.md) (§6).

Ces cas ont $k$ constant ou des interfaces sur des nœuds. Ils ne disent rien de l'erreur sur les **vrais** matériaux,
d'où la suite.

## 3. Vérification de la solution déterministe

Script : `verif_solveur.py`. Le test d'espace porte sur le matériau de production **le plus contrasté** de chaque cas :
$k = (0.32, 1.77, 0.99)$ et $s = (0.50, 1.41, 1.44)$. La référence est calculée sur 6144 mailles.

### 3.1 Espace

<p align="center"><img src="../presentation/figures/v_espace.png" width="85%"></p>

**Conductivité.**
- L'ordre est **2** si les interfaces $x = 1/3$ et $2/3$ tombent sur des nœuds ($N + 1$ multiple de 3), et
  **1** (0.87) sinon. En effet, la conductivité est évaluée au milieu des mailles : une interface située dans une
  maille est déplacée d'au plus $h/2$.
- La production ($N = 50$, $N + 1 = 51 = 3 \times 17$) est dans le bon cas.
- À $N = 50$, l'erreur vraie sur $T^*$ vaut $5.0\cdot10^{-5}$. L'extrapolation de Richardson sur $N + 1 = 51, 102, 204$
  donne un ordre observé de 2.00, une erreur estimée de $5.0\cdot10^{-5}$ et un GCI de $6.2\cdot10^{-5}$ (Roache, 1998).
  L'estimateur fonctionne : il encadre l'erreur vraie.

**Source.**
- L'ordre est **1** même avec des interfaces sur des nœuds (0.97 ; 0.95 sinon). La source est échantillonnée aux nœuds,
  et le nœud d'interface prend la valeur d'un seul côté : `zones(1/3)` vaut 1.
- À $N = 50$, l'erreur sur $T^*$ pour ce matériau est de $9.9\cdot10^{-4}$ (1 %). Richardson donne un ordre de 0.96 et
  une erreur estimée de $1.0\cdot10^{-3}$.
- **Correction possible, non appliquée** : moyenner la source sur la maille duale $[x_i - h/2, x_i + h/2]$. On retrouve
  alors l'ordre **2.00** dans les deux familles de maillages (`source_moyennee` dans le script).

**Sur les statistiques, l'erreur d'espace est bien plus petite** qu'en un tirage. Les valeurs ci-dessous concernent
l'observable $T = h\sum_i u_i$ à $N = 50$ : la source est calculée exactement par affinité, la conductivité par
Gauss–Hermite.

| | $E[T^*]$ de référence ($\int u$) | erreur sur $E[T^*]$ | erreur sur l'écart-type |
|---|---|---|---|
| Conductivité | 0.084880 | $3.4\cdot10^{-5}$ | $5.0\cdot10^{-6}$ |
| Source | 0.083333 ($= 1/12$) | $3.2\cdot10^{-5}$ ($= h^2/12$) | $1.7\cdot10^{-6}$ |

En source, l'erreur d'un tirage est affine en $s$. Or $E[s] = (1, 1, 1)$ donne une source uniforme, sans saut : il ne
reste que l'erreur de la formule des trapèzes, $h^2/12$.

### 3.2 L'observable $T$ : un biais de 2 %, corrigé

L'ancienne observable de production, la moyenne des nœuds, vaut $\frac1N\sum_i u_i = \frac{N+1}{N}\, h\sum_i u_i$, où
$h\sum_i u_i$ est la formule des trapèzes (exacte au bord, où $u = 0$) qui approche $\int_0^1 u\,dx$ à l'ordre 2.
**Elle surestimait donc $\int u$ d'un facteur $1 + 1/N$**, soit +2 %, une erreur d'ordre 1 (courbe en tirets de la
figure).

| | $\int u$ (référence) | ancienne observable, $N = 50$ | biais |
|---|---|---|---|
| Source, $E[T^*]$ | $1/12 = 0.08333$ | 0.08497 | $1.7\cdot10^{-3}$ |
| Conductivité, $E[T^*]$ | 0.08488 | 0.08654 | $1.7\cdot10^{-3}$ |

**Correction appliquée** : l'observable de production est maintenant $T = h\sum_i u_i$, définie une seule fois
(`chaleur.cas.temperature_moyenne`) et utilisée par `main.py`, `main_reduction.py`, les figures et les scripts de
vérification. Toutes les valeurs absolues de $T$ ont été multipliées par $N/(N+1) = 50/51$. Les rapports ($z$,
$W_1/\sigma$, biais/IC, $n^*$) ne changent pas, et les comparaisons appariées (réduit ou Liouville contre Monte Carlo)
n'étaient pas affectées, puisqu'elles utilisaient la même définition des deux côtés. `main_liouville.py` calcule encore
la moyenne des nœuds : ses résultats sont cohérents entre eux, mais 2 % au-dessus des autres en valeur absolue.

### 3.3 Temps

<p align="center"><img src="../presentation/figures/v_temps.png" width="85%"></p>

- **Tolérance du BDF** (Hairer et Wanner, 1996). L'erreur $\max_t |T(t) - T_{\text{ref}}(t)|$ est proportionnelle à rtol
  (pentes 0.86 et 0.99), contre une référence à rtol $= 10^{-12}$. À la tolérance de production ($10^{-6}$), elle vaut
  au plus $2.8\cdot10^{-7}$ (conductivité) et $4.6\cdot10^{-7}$ (source) sur 20 matériaux de production. C'est
  négligeable.
- **Cohérence entre le transitoire et l'équilibre.** $\|u(t) - u^*\|_h$ décroît en $e^{\lambda_1 t}$, où $\lambda_1$
  est la plus grande valeur propre de $A(\nu)$ (assemblée en matrice dense). Les pentes mesurées égalent $\lambda_1$ à
  $10^{-4}$ près :
  - matériau le plus lent $k = (0.62, 1.26, 0.46)$ : $\lambda_1 = -5.48$ ;
  - matériau le plus rapide $k = (2.43, 0.53, 1.84)$ : $\lambda_1 = -17.24$ ;
  - source : $\lambda_1 = -9.87 \approx -\pi^2$.
- **Conséquence** : à $t_f = 1$, les trajectoires de `main.py` ne sont pas toutes à l'équilibre. L'écart
  $\max|u(t_f) - u^*|$ vaut $3.0\cdot10^{-3}$ en conductivité, à cause du matériau le plus lent ($e^{-5.48} = 4\cdot10^{-3}$),
  contre $4.8\cdot10^{-5}$ en source. C'est pour cela que $T^*$ est calculé par `stationnaire`, et non pris en $t_f$.
- **Opérateur.** $A(\nu)$ est exactement symétrique et $\lambda_{\max} < 0$ pour les 1000 matériaux de production. Pour
  $k = 1$, le spectre égale $-\frac{4}{h^2}\sin^2\frac{j\pi h}{2}$ à $6\cdot10^{-14}$ près.

## 4. Monte Carlo

Script : `verif_monte_carlo.py`.

### 4.1 Des références indépendantes du Monte Carlo

- **Source : exacte.** $A$ est fixe, $b$ est linéaire en $s$ et $u_0$ est fixé, donc $u(t; s)$ est **affine** en $s$.
  On a $T(t; s) = T(t; 0) + \sum_m s_m g_m(t)$, d'où $E[T] = T(t; E[s])$ et
  $\operatorname{Var} T = \frac{1}{12}\sum_m g_m^2$, avec $M + 1 = 4$ résolutions.
  - Contrôle : cette formule redonne les 500 trajectoires de `main.py` à $1.3\cdot10^{-6}$ près (tolérance du BDF).
  - Elle donne aussi la loi exacte de $T^*$, sans résolution.
- **Conductivité : quadrature de Gauss–Hermite tensorisée** en $\log k$ (Xiu, 2010). $u^*$ est une fonction rationnelle
  de $k$, sans pôle pour $k > 0$, donc analytique en $\log k$ : la convergence est **spectrale**. On utilise $q^3$
  résolutions.
  - $E[T^*]$ : l'écart à $q = 12$ vaut $7\cdot10^{-7}$ à $q = 3$, $10^{-11}$ à $q = 6$ et $6\cdot10^{-16}$ à $q = 10$.
  - $E[T(t)]$ : on prend $q = 6$ ; l'écart entre $q = 5$ et $q = 6$ vaut $3.5\cdot10^{-7}$.

| | $E[T^*]$ | écart-type de $T^*$ |
|---|---|---|
| Conductivité (Gauss–Hermite, $q = 12$) | 0.08484663 | 0.01741641 |
| Source (exacte) | 0.08330129 | 0.01456031 |

<p align="center"><img src="../presentation/figures/v_references.png" width="85%"></p>

### 4.2 Convergence de l'estimateur

On fait $R = 200$ répétitions indépendantes de 1000 tirages chacune, sur $T^*$ et avec le vrai solveur
($2\cdot10^5$ résolutions par cas).

<p align="center"><img src="../presentation/figures/v_convergence_mc.png" width="95%"></p>

- **Convergence en $1/\sqrt n$** (Caflisch, 1998). Les pentes de la RMSE sont −0.53 et −0.50 pour la moyenne, −0.49 et
  −0.52 pour l'écart-type (conductivité et source). La RMSE de la moyenne suit $\sigma/\sqrt n$ sans constante cachée.
- **Couverture de l'IC à 95 %** : la fraction des répétitions dont l'IC $\bar T \pm 1.96\,\hat\sigma/\sqrt n$ contient
  la vraie valeur.
  - À $n = 1000$ : 0.955 (conductivité) et 0.950 (source).
  - En source, la formule affine donne une estimation précise : $10^4$ répétitions de $n = 500$ couvrent à 0.946 ± 0.006.
  - Aux petits $n$ ($n < 100$), l'IC **sous-couvre** : 0.91 en conductivité, 0.93 en source. Il repose sur le théorème
    central limite, qui n'est qu'asymptotique, et $T^*$ est asymétrique en conductivité. À $n = 500$, l'IC est fiable.
  - Les points d'une même répétition sont corrélés d'un $n$ à l'autre (moyennes cumulées) : les écarts à 0.95 par
    paquets (vers 0.91 en source autour de $n = 300$–$500$) sont des fluctuations. La formule affine reproduit
    exactement ces mêmes valeurs avec ces mêmes tirages.
- **Loi** : on mesure la distance de Kolmogorov–Smirnov $\sup|F_n - F|$ à un échantillon indépendant de $10^5$
  (conductivité) ou à la loi exacte (source). Elle suit la valeur asymptotique $0.87/\sqrt n$ (pentes −0.49) et reste
  sous la borne DKW à 95 % (Massart, 1990). Les histogrammes de `main.py` convergent donc vers la bonne loi, au rythme
  attendu.

### 4.3 Le run de production de `main.py` (500 tirages, graine 2026)

<p align="center"><img src="../presentation/figures/v_production.png" width="95%"></p>

| | $E[T^*]$ Monte Carlo | référence | écart | $z = $ écart $/ (\hat\sigma/\sqrt n)$ |
|---|---|---|---|---|
| Conductivité | 0.08570 ± 0.00155 | 0.08485 | $+8.5\cdot10^{-4}$ | +1.08 |
| Source | 0.08511 ± 0.00132 | 0.08330 | $+1.8\cdot10^{-3}$ | **+2.68** |

- **Conductivité** : l'écart est compatible avec l'IC, et $|z(t)| \le 1.09$ à tous les instants.
- **Source : la référence exacte sort de l'IC à 95 %**, avec $z = 2.68$ à tous les instants (ce sont les mêmes
  tirages, d'où une courbe $z(t)$ plate).
  - La cause est le tirage lui-même : la moyenne des 500 valeurs de $s_2$ vaut 1.0435, soit **3.4σ** au-dessus de 1, et
    le test de Kolmogorov–Smirnov de $s_2$ contre $\mathcal U(0.5, 1.5)$ donne $p = 0.003$. Les deux autres composantes
    sont normales ($z = 0.02$ et $0.20$).
  - Or $T^*$ est surtout sensible à $s_2$ : c'est la zone centrale, première direction du sous-espace actif
    $(0.39, 0.82, 0.43)$.
  - Un écart de 2.68σ arrive une fois sur 135 environ. Le §4.2 montre que l'IC est bien calibré : ce n'est pas un bug.
- **On ne change pas la graine.** Choisir une graine après avoir vu le résultat biaiserait l'étude. Les comparaisons
  appariées (réduit et Liouville contre Monte Carlo, sur les mêmes tirages) ne sont pas affectées. En revanche, la
  phrase « $E[T^*] = 0.0851 \pm 0.0013$ » de la note sur la réduction est un IC qui, cette fois, ne contient pas la
  vraie valeur 0.0833.
- **Écart-type** : $\hat\sigma(t)/\sigma_{\text{ref}}(t)$ vaut environ 1.015 (conductivité) et 1.037 (source), dans la
  zone à 95 % ($\pm 0.062$).

## 5. Le modèle réduit dans la boucle de propagation d'incertitude

Script : `verif_reduction.py`. Le réduit est appris sur les 400 premiers matériaux de `main.py`, comme dans
`main_reduction.py`.

### 5.1 Décomposition hors ligne / en ligne

$A(\nu)$ et $b(\nu)$ sont **affines** en $\nu$ ($k$ ou $s$), donc

$$
\hat A(\tilde\nu) = \hat A_0 + \sum_m \tilde\nu_m \hat A_m, \qquad \hat c(\tilde\nu) = \hat c_0 + \sum_m \tilde\nu_m \hat c_m,
\qquad \hat A_m = V^\top\big(A(e_m) - A(0)\big)V,
$$

avec $\tilde\nu = D_\nu(E_\nu(\nu))$ (Benner et al., 2015). Les matrices $\hat A_m$ se calculent une fois. En ligne,
l'équilibre ne demande qu'un système $d_u \times d_u$, résolu en lot.

- **Contrôle** : la décomposition égale l'assemblage complet suivi de la projection (`GalerkinLineaire.operateur`) à
  $2\cdot10^{-14}$ près.
- **Coût par tirage** à l'équilibre :

  | | Coût |
  |---|---|
  | Complet (`stationnaire`) | 0.19 à 0.20 ms |
  | Réduit tel qu'il est codé, avec assemblage de $A$ en dimension $N$ | 0.17 à 0.22 ms |
  | Réduit avec décomposition affine | **0.27 µs** |

  Sans la décomposition, le réduit à l'équilibre ne fait gagner presque rien (le gain de 70 à 90 fois annoncé dans
  la note sur la réduction concerne le transitoire). Avec elle, le gain est d'environ 700 fois, ce qui rend possible un
  Monte Carlo du réduit à $10^5$ tirages.

### 5.2 Biais du réduit contre erreur du Monte Carlo

Le biais du réduit sur $E[T^*]$ se calcule **exactement** : on applique au réduit la même référence (affinité ou
Gauss–Hermite) qu'au modèle complet.

<p align="center"><img src="../presentation/figures/v_reduit_uq.png" width="85%"></p>

| | $E[T^*]$ réduit | biais | écart-type réduit / complet | $n^*$ |
|---|---|---|---|---|
| Conductivité, $d_u = d_\nu = 2$ | 0.084504 | $-3.4\cdot10^{-4}$ (−0.40 %) | 0.01682 / 0.01742 | $\approx 10^4$ |
| Conductivité, $d_u = d_\nu = 3$ | 0.084873 | $+2.6\cdot10^{-5}$ (+0.03 %) | 0.01722 / 0.01742 | $\approx 2\cdot10^6$ |
| Source, $d_u = d_\nu = 2$ | 0.083300 | $-1.6\cdot10^{-6}$ | 0.01451 / 0.01456 | $\approx 3\cdot10^8$ |
| Source, $d_u = d_\nu = 3$ | 0.083309 | $+7.8\cdot10^{-6}$ | 0.01453 / 0.01456 | $\approx 10^7$ |

*$n^* = (1.96\,\sigma/|\text{biais}|)^2$ : nombre de tirages au-delà duquel l'IC à 95 % du Monte Carlo complet devient
plus petit que le biais du réduit.*

- **La RMSE mesurée du Monte Carlo réduit** ($R = 100$ répétitions, $n \le 10^5$) suit
  $\sqrt{\text{biais}^2 + \sigma^2/n}$. À $n = 10^5$, elle vaut $3.49\cdot10^{-4}$ contre $3.47\cdot10^{-4}$ attendu en
  conductivité 2/2. Le réduit plafonne à son biais : c'est le comportement prévu pour un modèle basse fidélité
  (Peherstorfer et al., 2018).
- **Lecture.**
  - Avec 500 tirages (IC ±0.0016), le réduit 2/2 est **4.6 fois plus précis qu'il n'en faut** en conductivité.
  - Au-delà de $10^4$ tirages, il faut le réduit 3/3, ou une estimation multifidélité (variable de contrôle :
    réduit sur beaucoup de tirages, complet sur quelques-uns) qui corrige le biais.
  - En source, le biais est négligeable à toute taille d'échantillon raisonnable.
  - L'écart-type du réduit 2/2 est trop faible de 3.4 % en conductivité, ce qui rejoint la queue haute sous-estimée
    vue dans la note sur la réduction (§7.3).

### 5.3 Taille de l'apprentissage et erreur selon $t$

<p align="center"><img src="../presentation/figures/v_apprentissage.png" width="85%"></p>

On teste sur les 100 derniers matériaux, jamais vus, en faisant varier le nombre de matériaux d'apprentissage de 5 à 400.

| Matériaux d'apprentissage | 5 | 25 | 100 | 400 |
|---|---|---|---|---|
| Conductivité 2/2 : erreur moyenne / max | 2.6 % / 20 % | 2.3 % / 24 % | 2.3 % / 22 % | 2.2 % / 22 % |
| Conductivité 3/3 : erreur moyenne | 0.75 % | 0.63 % | 0.65 % | 0.61 % |
| Conductivité : angle entre $W$ et $W_{400}$ ($d_\nu = 2$) | 3.3° | 0.3° | 0.1° | 0 |
| Conductivité 2/2 : biais sur $E[T^*]$ | $-6.2\cdot10^{-4}$ | $-3.2\cdot10^{-4}$ | $-3.9\cdot10^{-4}$ | $-3.4\cdot10^{-4}$ |
| Source 2/2 : erreur moyenne / max | 1.2 % / 4.6 % | 1.2 % / 4.6 % | 1.2 % / 4.5 % | 1.2 % / 4.5 % |

- **400 matériaux, c'est bien plus que nécessaire** : l'erreur est stabilisée dès 25 matériaux, et 5 suffisent presque.
  Le problème est régulier et le modèle n'a que $d_u \times N$ et $M \times d_\nu$ paramètres.
- **Source : le sous-espace actif est exact dès le premier matériau** (angle nul). $u^*$ est affine en $s$, donc
  $J = \partial u^*/\partial s$ ne dépend pas de $s$, et $C = J^\top J$ est connu sans échantillonnage
  (Constantine, 2015).
- **Erreur selon $t$** (modèle retenu, $d_u = 2$) :
  - à $t = 0$, elle vaut 0.5 % (conductivité) et 0.3 % (source) : c'est la projection de $u_0$, commune à tous les
    matériaux ;
  - elle monte pendant le transitoire puis se stabilise à l'équilibre ;
  - **en source, les trois courbes se confondent** : à $d_u = 2$, toute l'erreur est de la projection, et ni la fermeture
    ni la réduction du matériau ne coûtent rien ;
  - en conductivité, la fermeture ajoute un peu ($2/3$ contre la projection) et la réduction du matériau encore un peu
    ($2/2$).

## 6. Bilan d'erreur

<p align="center"><img src="../presentation/figures/v_bilan.png" width="85%"></p>

| Erreur absolue sur $E[T^*]$ | Conductivité | Source |
|---|---|---|
| Monte Carlo, $n = 500$ : demi-largeur de l'IC à 95 % | $1.6\cdot10^{-3}$ | $1.3\cdot10^{-3}$ |
| Monte Carlo, $n = 500$ : écart réalisé (graine 2026) | $8.5\cdot10^{-4}$ | $1.8\cdot10^{-3}$ |
| Réduit $d_u = d_\nu = 2$ : biais | $3.4\cdot10^{-4}$ | $1.6\cdot10^{-6}$ |
| Réduit $d_u = d_\nu = 3$ : biais | $2.6\cdot10^{-5}$ | $7.8\cdot10^{-6}$ |
| Espace, $N = 50$ | $3.4\cdot10^{-5}$ | $3.2\cdot10^{-5}$ |
| Temps, BDF rtol $10^{-6}$ (sur $T(t)$, max en $t$) | $2.8\cdot10^{-7}$ | $4.6\cdot10^{-7}$ |
| Référence (Gauss–Hermite $q = 10$ / exacte) | $6\cdot10^{-16}$ | exacte |

L'ancienne définition de $T$ (moyenne des nœuds) ajoutait $1.7\cdot10^{-3}$ dans les deux cas : elle ne figure plus
dans le bilan depuis sa correction (§3.2).

**Conclusions.**
1. **Les erreurs numériques sont maîtrisées.** L'erreur d'espace ($N = 50$) est environ 45 fois sous l'erreur
   statistique, celle de temps (rtol $10^{-6}$) plus de 3000 fois : ni le maillage ni la tolérance ne sont à revoir
   pour la précision actuelle.
2. **Une erreur domine ($\approx 1.5\cdot10^{-3}$)** : l'erreur statistique du Monte Carlo à 500 tirages. Le biais de
   l'ancienne définition de $T$, au même niveau, est corrigé.
3. **Le réduit 2/2 est valide pour la propagation d'incertitude à cette précision** : biais 4.6 fois plus petit que
   l'IC en conductivité, négligeable en source. Il cesse de l'être vers $10^4$ tirages en conductivité.
4. **Le run de production source sort de son IC (2.7σ)** à cause d'un tirage malchanceux de $s_2$. C'est rare mais
   normal, et c'est documenté plutôt que corrigé.

**Appliqué** : $T = h\sum_i u_i$, qui supprime le biais de 2 % (§3.2).

**Recommandations (non appliquées).**
- Moyenner la source sur la maille pour retrouver l'ordre 2 en source.
- Garder $N + 1$ multiple de 3 si $N$ change.
- Pour viser mieux que $10^{-4}$ sur $E[T^*]$ : un Monte Carlo du réduit 3/3, ou multifidélité.

## 7. Reproduire

```bash
python3 main.py                                  # Monte Carlo (partie 1), écrit resultats/monte_carlo_*.npz
python3 validation/valid_solveur.py              # vérification du code (rappel)
python3 validation/valid_monte_carlo.py
python3 validation/valid_reduction_lineaire.py
python3 validation/verif_solveur.py              # vérification de la solution : espace, temps, équilibre (10 s)
python3 validation/verif_monte_carlo.py          # Monte Carlo contre références exactes (2 min)
python3 validation/verif_reduction.py            # réduit dans la propagation d'incertitude (20 s)
python3 presentation/figures_validation.py       # figures de cette note et de la présentation
cd presentation && pdflatex validation.tex && pdflatex validation.tex
```

Chaque script `verif_*` écrit une figure de synthèse `resultats/verif_*.png` et ses résultats dans
`resultats/verif_*.npz`. Ces derniers ne sont pas versionnés et servent à `figures_validation.py`.

## Références

- P. Benner, S. Gugercin, K. Willcox, A survey of projection-based model reduction methods for parametric dynamical
  systems, *SIAM Review* 57(4):483–531, 2015. <https://doi.org/10.1137/130932715>
- R. E. Caflisch, Monte Carlo and quasi-Monte Carlo methods, *Acta Numerica* 7:1–49, 1998.
  <https://doi.org/10.1017/S0962492900002804>
- P. G. Constantine, *Active Subspaces: Emerging Ideas for Dimension Reduction in Parameter Studies*, SIAM, 2015.
  <https://doi.org/10.1137/1.9781611973860>
- E. Hairer, G. Wanner, *Solving Ordinary Differential Equations II: Stiff and Differential-Algebraic Problems*,
  2e éd., Springer, 1996. <https://doi.org/10.1007/978-3-642-05221-7>
- P. Massart, The tight constant in the Dvoretzky–Kiefer–Wolfowitz inequality, *Annals of Probability*
  18(3):1269–1283, 1990. <https://doi.org/10.1214/aop/1176990746>
- W. L. Oberkampf, C. J. Roy, *Verification and Validation in Scientific Computing*, Cambridge University Press, 2010.
  <https://doi.org/10.1017/CBO9780511760396>
- B. Peherstorfer, K. Willcox, M. Gunzburger, Survey of multifidelity methods in uncertainty propagation, inference,
  and optimization, *SIAM Review* 60(3):550–591, 2018. <https://doi.org/10.1137/16M1082469>
- P. J. Roache, *Verification and Validation in Computational Science and Engineering*, Hermosa, 1998.
- P. J. Roache, Code verification by the method of manufactured solutions, *Journal of Fluids Engineering*
  124(1):4–10, 2002. <https://doi.org/10.1115/1.1436090>
- D. Xiu, *Numerical Methods for Stochastic Computations: A Spectral Method Approach*, Princeton University Press,
  2010.
