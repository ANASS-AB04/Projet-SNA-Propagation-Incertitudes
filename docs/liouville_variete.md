# Liouville sur l'espace latent de la variété : volumes finis, nombre de modes, maillages, coûts

*Partie 2, étape 3 du projet : équation de la chaleur 1D à conductivité **ou** source aléatoire.*

La variété conditionnée ([`reduction_non_lineaire.md`](reduction_non_lineaire.md)) atteignait le plancher de
quadrature en Liouville, mais seulement par les caractéristiques. Cette note applique la méthode du support :
matériaux latents pondérés, puis volumes finis upwind conservatifs sous CFL (support d'A. Iollo, p. 3). Elle fait
aussi trois autres choses :

- justifier le nombre de modes par un seuil de bruit mesuré ;
- refaire l'étude sur trois maillages ;
- comparer les coûts hors ligne et en ligne.

Code : [`main_modes.py`](../main_modes.py), [`main_liouville_variete.py`](../main_liouville_variete.py),
[`main_vitesses.py`](../main_vitesses.py), et dans [`reduction/liouville.py`](../reduction/liouville.py)
`MateriauxLatents.grille` et `VolumesFinisNuages`. Tests :
[`validation/valid_liouville_variete.py`](../validation/valid_liouville_variete.py).

---

## 1. Ce qui était demandé, et ce qui a été ajusté

| Demande | Difficulté | Ce qui est fait |
|---|---|---|
| maillages 75 et 100 | avec 75 ou 100 nœuds, les interfaces $x = 1/3, 2/3$ tombent entre deux nœuds : la conductivité passe de l'ordre 2 à l'ordre 1 (0,87 ; [`validation.md`](validation.md) §3.1) | $N + 1 = 75$ et $102$ mailles ($N = 74$ et $101$ nœuds), interfaces sur des nœuds ; $102 = 2 \times 51$ contient les nœuds de $N = 50$ |
| gaussienne tronquée et normalisée pour $\eta$ | juste en conductivité, où $\eta = \log k / 0{,}3 \sim \mathcal N(0, 1)$ ; en source, $\eta = (s - 1)\sqrt{12} \sim \mathcal U(-\sqrt3, \sqrt3)$, et une gaussienne changerait la loi des matériaux | conductivité : gaussienne tronquée à $\pm 4{,}5$, poids normalisés ; source : loi uniforme exacte (§4) |
| volumes finis upwind | l'état initial est fixé : chaque loi conditionnelle est un Dirac, que les caractéristiques suivent exactement ; l'upwind le diffuse (ordre 1 sur les moments, 1/2 en Wasserstein) | volumes finis faits ; les caractéristiques de la même dynamique restent la référence qui isole leur erreur (§5) |
| nombre de vecteurs | $d_u = 2$ est imposé par la Liouville en 2D (support, p. 2) ; ce qui se choisit, c'est le nombre $r$ de modes que corrige le décodeur | seuil = bruit mesuré, $r(N)$, puis preuve a posteriori contre le problème continu (§2) |
| vitesses | à $N \le 101$, le complet exact coûte 0,5 ms par matériau à $N = 50$ : le réduit ne peut pas gagner en ligne | mesure à précision égale, gain de la quadrature séparé de celui de la réduction, prolongement en $N$ jusqu'au croisement (§7) |

## 2. Nombre de modes : au-delà du seuil, ce n'est que du bruit

### 2.1 Le bruit est mesuré, pas choisi

Le seuil vient du bruit des clichés, mesuré aux 400 matériaux d'apprentissage et aux mêmes instants
(`main_modes.py`). On en distingue deux sources :

- **la tolérance du BDF**, $E_\text{BDF} = X_\text{BDF} - X_N$. Ce sont les clichés de `main.py` (rtol $10^{-6}$),
  qui donnent la base POD du décodeur ;
- **la discrétisation**, $E_\text{disc} = X_N - X_c$. $X_N$ est le modèle discret, exact en temps ; $X_c$ est le
  problème continu aux mêmes nœuds (série exacte en source, différences finies à $N + 1 = 2550$ en conductivité).

On applique trois critères, en norme $L^2(0,1)$ et en norme d'énergie (celle de la perte) :

- **Énergie.** $d^* = \min\{d : \|(I - P_d)(X - \bar u)\|_F \le \|E_\text{disc}\|_F\}$, sur la base du décodeur, avec
  les clichés pondérés comme dans la perte. La réduction n'a pas à être plus précise que le modèle « vérité » ne l'est
  vis-à-vis de l'EDP (Quarteroni, Manzoni et Negri, 2016). On en tire $r(N) = \max(d^*_{L^2}, d^*_\text{énergie}) - 2$
  modes corrigés.
- **Weyl.** $|\sigma_i(X + E) - \sigma_i(X)| \le \|E\|_2$ (Stewart et Sun, 1990). Un $\sigma_i < \|E\|_2$ peut venir du
  bruit seul.
- **Wedin.** $\sin\theta(V_d(X_\text{BDF}), V_d(X_c)) \le \|E\|_2 / (\sigma_d - \sigma_{d+1})$ (Wedin, 1972). Au-delà
  du seuil, les modes changent avec le maillage : c'est l'erreur du schéma, pas la physique.

Le seuil de Gavish et Donoho (2014) vise un bruit blanc de niveau inconnu. Ici, le bruit est structuré et mesuré :
d'où Weyl et le critère d'énergie, avec ce bruit.

### 2.2 Résultats

| | $N + 1$ | $\|E_\text{BDF}\|_2$ | $\|E_\text{disc}\|_2$ ($L^2$ / énergie) | $\sigma_i > \|E\|_2$ ($L^2$ / énergie) | $d^*$ ($L^2$ / énergie) | $r$ |
|---|---|---|---|---|---|---|
| conductivité | 51 | 1,1e-5 | 3,4e-3 / 1,1e-2 | 8 / 11 | 11 / 16 | **14** |
| | 75 | 1,1e-5 | 1,6e-3 / 5,0e-3 | 10 / 12 | 13 / 21 | **19** |
| | 102 | 1,1e-5 | 8,6e-4 / 2,7e-3 | 11 / 15 | 15 / 25 | **23** |
| source | 51 | 2,0e-5 | 6,3e-2 / 2,2e-1 | 3 / 4 | 3 / 4 | **2** |
| | 75 | 2,0e-5 | 4,3e-2 / 1,5e-1 | 3 / 4 | 4 / 4 | **2** |
| | 102 | 2,0e-5 | 3,2e-2 / 1,1e-1 | 3 / 4 | 4 / 4 | **2** |

*$\|E_\text{BDF}\|_2$ en norme $L^2$. Figures : `resultats/modes_{conductivite,source}.png`.*

**Lecture.**
1. **Le bruit qui compte est la discrétisation.** Elle dépasse la tolérance du BDF de 60 à 3500 fois. Avec le seul
   bruit du BDF, on garderait 15 à 19 modes en conductivité et 7 à 8 en source, à tous les maillages.
2. **En conductivité, $r$ croît avec le maillage : 14, 19, 23.** $\|E_\text{disc}\|$ décroît en $h^2$ : rapports 2,1
   et 1,86, contre $(75/51)^2 = 2{,}16$ et $(102/75)^2 = 1{,}85$. Un modèle plus juste laisse donc plus de modes
   au-dessus du bruit. Les 48 modes corrigés jusqu'ici à $N = 50$ en contenaient 34 de bruit.
3. **En source, $r = 2$ à tous les maillages.** La source est échantillonnée aux nœuds : l'erreur reste d'ordre 1,
   et elle est grande ([`validation.md`](validation.md) §3.1). Quatre modes seulement la dépassent.
4. **Wedin le confirme en source.** Le sous-espace des 4 premiers modes s'écarte de celui du continu de 20 %, 14 %
   puis 10 % ($\sin\theta$, ordre 1). Celui des 3 premiers s'en écarte de 4 % au plus, ceux de 5 à 9 modes de 6 à
   63 %. En conductivité, l'erreur du schéma est plus petite : les sous-espaces restent à $10^{-3}$ près jusqu'à
   $d = 5$, et à 7 % près jusqu'à $d = 21$.

### 2.3 Preuve a posteriori : $r$ modes contre tout le complément ($N = 50$)

Deux décodeurs ont été entraînés avec la même perte (complète) : l'un ne corrige que $r = 14$ modes (conductivité) ou
$r = 2$ (source), l'autre corrige tout le complément ($N - 2 = 48$ modes). On les compare par la Galerkin sur la
variété, sur les 100 matériaux de test. Les moments de $T$ sont calculés par quadrature, sans bruit Monte Carlo
(Gauss-Hermite $8^3$ en conductivité, Gauss-Legendre $4^3$ sur le support en source).

| | champ, contre le discret | champ, contre le continu | $\max_t \|\Delta E[T]\|$, contre le discret | contre le continu |
|---|---|---|---|---|
| conductivité : modèle discret | — | 1,5e-4 | — | 1,5e-4 |
| conductivité : $r = 48$ | 8,1e-4 | 8,3e-4 | 2,8e-5 | 1,8e-4 |
| conductivité : $r = 14$ | 8,2e-4 | 8,4e-4 | 2,4e-5 | 1,7e-4 |
| source : modèle discret | — | 2,2e-3 | — | 1,5e-4 |
| source : $r = 48$ | 8,9e-5 | 2,2e-3 | 1,0e-6 | 1,5e-4 |
| source : $r = 2$ | 1,4e-4 | 2,2e-3 | 8,2e-7 | 1,5e-4 |

*Champ : erreur relative $L^2$ en $(x, t)$, moyenne sur les 100 matériaux de test.*

**Lecture.**
1. **Contre le continu, les deux décodeurs ont la même erreur**, à 3 % près, dans les deux cas. Le reste n'est que
   du bruit.
2. **En source**, le décodeur à 48 modes colle mieux au modèle discret (8,9e-5 contre 1,4e-4). Mais l'écart au
   continu est 15 à 25 fois plus grand (2,2e-3) : c'est l'erreur du schéma, que les modes en plus ne font que
   reproduire.
3. **En conductivité**, l'erreur de 8e-4 sur le champ vient de l'ajustement du réseau, pas des modes écartés. Elle ne
   bouge pas entre 14 et 48 modes. Le décodeur reste au-dessus du bruit du schéma (1,5e-4) : il faudrait entraîner
   plus, pas corriger plus de modes.
4. **Dans la Liouville par les caractéristiques** (`main_variete.py --modes r`), les décodeurs réduits tombent sur le
   même plancher de quadrature que ceux à 48 modes :
   - $\max_t |\Delta E[T(t)]|$ contre la référence : 5,7e-5 contre 5,6e-5 en conductivité, 1,7e-5 contre 2,0e-5 en
     source ;
   - écarts appariés au complet : 2,1e-5 contre 2,5e-5 en conductivité, 1,6e-5 contre 2,0e-5 en source.

## 3. Maillages et Monte Carlo

Les maillages $N + 1 = 75$ et $102$ ont leurs interfaces sur des nœuds. La graine est la même, donc les nombres
aléatoires sont communs aux trois maillages et leurs écarts sont peu bruités. Calculs :

- **Monte Carlo de `main.py`** (500 tirages BDF, `--N 74` et `--N 101`) : il donne les clichés de la POD et les
  matériaux d'apprentissage et de test. Les matériaux sont ceux de $N = 50$.
- **Références à $2^{20}$ tirages** (`main_reference.py --N … --sans-convergence`) : prévues sur PlaFRIM, pas
  encore faites (§8).
- **Erreur de discrétisation des moments, sans bruit Monte Carlo.** La même quadrature est appliquée au modèle
  discret et au continu ([`validation/references.py`](../validation/references.py)).

| | $N + 1 = 51$ | 75 | 102 | ordre | IC à 95 % de la référence ($N = 50$) |
|---|---|---|---|---|---|
| conductivité : $\max_t \|\Delta E[T(t)]\|$ | 1,5e-4 | 6,9e-5 | 3,7e-5 | 2,00 | 9,7e-5 |
| conductivité : $\|\Delta E[T^*]\|$ | 3,4e-5 | 1,6e-5 | 8,4e-6 | 2,00 | 3,3e-5 |
| conductivité : $\max_t \|\Delta \sigma[T(t)]\|$ | 1,5e-5 | 7,0e-6 | 3,8e-6 | 2,00 | |
| source : $\max_t \|\Delta E[T(t)]\|$ | 1,5e-4 | 6,8e-5 | 3,7e-5 | 2,00 | 2,8e-5 |
| source : $\|\Delta E[T^*]\|$ | 3,2e-5 | 1,5e-5 | 8,0e-6 | 2,00 | 2,8e-5 |
| source : $\sigma[u]$, $L^2$ relative | 4,0e-3 | 2,7e-3 | 2,0e-3 | **1,01** | |

*Ordre observé sur les deux maillages les plus fins (Roache, 1998).*

**Lecture.**
1. **À $N = 50$, contre le problème continu, c'est le maillage qui limite**, pas la référence.
   L'erreur de discrétisation de $E[T(t)]$ (1,5e-4) dépasse l'IC de la référence (9,7e-5 en conductivité, 2,8e-5 en
   source).
2. **À $N + 1 = 102$, les deux erreurs sont du même ordre** (3,7e-5) : l'étude de maillage a donc un sens.
3. **L'équilibre discret est exact aux nœuds** (écart $10^{-15}$).
4. **En source, $\sigma[u]$ est d'ordre 1** : la source est échantillonnée aux nœuds. $E[u]$ reste d'ordre 2, car
   $E[s] = 1$ partout.

## 4. Matériaux latents : la grille

Les matériaux latents sont $\eta_q = p(\nu_q)$, l'entrée matériau du décodeur, et $\nu_q = \varphi^{-1}(m + s\,\eta_q)$.
Ils forment une grille tensorielle $k^3$ de poids $w_q$ (`MateriauxLatents.grille`), qui représente la loi de $\eta$
(support, p. 3).

**Conductivité : gaussienne tronquée et normalisée.**
- $k$ points équidistants de $[-a, a]$, au pas $h = 2a/(k-1)$ ; poids $\propto e^{-\eta^2/2}$, normalisés à
  $\sum_q w_q = 1$.
- C'est la règle des trapèzes sur $\mathbb R$, restreinte à $[-a, a]$. Pour une gaussienne, elle converge comme
  $e^{-2\pi^2/h^2}$ (Trefethen et Weideman, 2014, §5).
- Par la formule de Poisson, pour $k$ pair, l'erreur sur la variance vaut au premier ordre
  $$\mathrm{var}(\eta) - 1 \approx 2\left(\tfrac{2\pi}{h}\right)^2 e^{-2\pi^2/h^2},$$
  à laquelle s'ajoute la masse perdue au-delà de $a + h/2$.
- À $a = 4{,}5$, cela donne 5,5e-2 ($k = 6$), 3,1e-4 ($k = 8$) et −6e-6 ($k = 10$, où la troncature domine). La
  formule est vérifiée à moins de 1 % près (test 1).

**Source : la vraie loi.**
- $\eta \sim \mathcal U(-\sqrt 3, \sqrt 3)^3$ : $k$ milieux de mailles, poids égaux.
- Leur variance vaut $1 - 1/k^2$. La grille est dilatée à la variance 1 : $T$ étant affine en $\eta$, $E[T]$ et
  $\sigma[T]$ deviennent exacts (écart $10^{-14}$).
- Les nœuds restent dans le support, donc dans le domaine d'apprentissage du décodeur.

**Choix.** $k = 10$ et $a = 4{,}5$, soit 1000 matériaux pour les caractéristiques. Les volumes finis tournent sur
$6^3 = 216$ nuages : leur erreur est celle de chaque nuage et ne dépend pas de leur nombre, alors que leur coût est
proportionnel au nombre de nuages.

**Étude de quadrature** (`--quadrature`, modèle complet par les caractéristiques). Les moments sont comparés à une
quadrature exacte (Gauss-Hermite $8^3$ en conductivité, formule affine en source), la loi de $T(t)$ à la référence :

| Conductivité | $Q$ | $\max_t \|\Delta E[T]\|$ | $\max_t \|\Delta\sigma[T]\|/\sigma$ | $\max_t W_1/\sigma$ | KS |
|---|---|---|---|---|---|
| grille, $a = 3$, $k = 10$ | 1000 | 3,1e-5 | 5,2e-3 | 0,065 | 0,059 |
| grille, $a = 4{,}5$, $k = 6$ | 216 | 2,7e-4 | 3,3e-2 | 0,29 | 0,24 |
| grille, $a = 4{,}5$, $k = 8$ | 512 | 1,9e-6 | 2,5e-4 | 0,18 | 0,16 |
| **grille, $a = 4{,}5$, $k = 10$** | 1000 | **1,7e-8** | **4,1e-6** | 0,12 | 0,11 |
| grille, $a = 4{,}5$, $k = 16$ | 4096 | 8,9e-8 | 1,8e-5 | 0,055 | 0,051 |
| QMC (Sobol brouillé ; Owen, 1997) | 256 | 8,7e-5 | 4,2e-3 | 0,031 | 0,026 |
| QMC | 1024 | 6,3e-6 | 3,0e-3 | **0,012** | 0,011 |
| QMC | 4096 | 1,6e-6 | 4,8e-4 | 0,0052 | 0,0056 |

| Source | $Q$ | $\max_t \|\Delta\sigma[T]\|/\sigma$ | $\max_t W_1/\sigma$ | KS |
|---|---|---|---|---|
| milieux, $k = 10$ | 1000 | 5,0e-3 ($= 1/2k^2$) | 0,0068 | 0,0054 |
| **milieux dilatés à la variance 1, $k = 10$** | 1000 | **9e-15** | 0,0064 | 0,0055 |
| milieux dilatés, $k = 16$ | 4096 | 8e-15 | 0,0023 | 0,0024 |
| QMC | 1024 | 3,4e-5 | 0,010 | 0,011 |
| QMC | 4096 | 1,1e-8 | 0,0045 | 0,0050 |

*En source, $E[T]$ est exact ($10^{-15}$) sur toutes les grilles.*

**Lecture.**
1. **Pour les moments, la grille gaussienne tronquée est imbattable.** À $a = 4{,}5$ et $k = 10$, l'erreur sur
   $E[T(t)]$ (1,7e-8) est 400 fois sous celle du QMC à 1024 points, et 5000 fois sous l'IC de la référence. À $a$ fixé,
   elle remonte au-delà de $k = 10$ : la coupure effective $a + h/2$ se rapproche de $a$, et la troncature domine.
2. **Pour la loi de $T$, elle est 10 fois moins bonne que le QMC de même taille** ($W_1/\sigma$ = 0,12 contre 0,012).
   Les atomes sont espacés de $h = 1$ en $\eta$ et leurs poids gaussiens concentrent la masse sur peu d'entre eux :
   $W_1$ ne décroît qu'en $h \propto 1/k$. Un $a$ plus petit resserre les atomes, mais la troncature dégrade alors les
   moments ($a = 3$ : $W_1/\sigma$ = 0,065, $|\Delta E|$ = 3,1e-5).
3. **En source, la grille uniforme dilatée gagne sur les deux tableaux** : moments exacts, et une loi un peu
   meilleure que le QMC de même taille.
4. **Choix** : la grille gaussienne ($a = 4{,}5$, $k = 10$) quand on vise les moments, comme ici ; le QMC si l'on vise
   la loi de $T$ en conductivité.

**Extrapolation.** En conductivité, les $\eta$ d'apprentissage restent dans $|\eta| \le 3{,}75$, et leur boîte
n'est pas symétrique. Sur la grille $k = 10$, 748 nœuds en sortent : là, le réseau extrapole, et $T$ y diffère du
complet de jusqu'à 0,40. Ces nœuds pèsent 4,5e-3 et contribuent pour 1,6e-6 à l'écart apparié de $E[T]$, qui est de
2,8e-5. Dans la boîte par nuage, le pire nuage finit avec 40 % de sa masse au bord de sa boîte ; son poids le rend
sans effet, et la masse au bord pondérée reste sous $10^{-14}$.

## 5. Volumes finis upwind par nuage

**Le schéma.** Pour chaque nuage, la loi conditionnelle de $z$ suit
$$\partial_t p_q + \nabla_z\cdot\big(g(z, \nu_q)\, p_q\big) = 0, \qquad p_q(0) \approx \delta_{z_0},$$
où $g = J^+ f_\nu(D)$ est la vitesse de Galerkin sur la variété. On reprend l'algorithme de `main_liouville.py` :
- flux upwind aux faces intérieures, parois fermées, CFL 0,9 ;
- gaussienne initiale de largeur $2\,\Delta z$, tronquée à la grille et normalisée.

`VolumesFinisNuages` ajoute deux choses :
- **un décodage par nuage** : chaque cellule $c$ est décodée avec le matériau du nuage, $T_q(c) = T(D(c; \nu_q))$, et
  la loi de $T(t)$ est celle des atomes $(T_q(c), w_q\, p_q(c, t))$ ;
- **un choix de boîte** : la boîte commune de `main_liouville.py`, ou une boîte par nuage. Celle-ci entoure le chemin
  du nuage, avec la même marge absolue que la boîte commune, et chaque nuage a son propre pas de temps.

Pourquoi la même marge absolue ? L'upwind étale la masse sur $\sqrt{|c|\,\Delta z\, t}$, quelle que soit la longueur
du chemin. Une marge proportionnelle au chemin enverrait au bord la masse des nuages qui bougent peu (16 % mesurés
sur $50 \times 20$ mailles).

$T^*$ est obtenu par la carte d'équilibre $\eta_q \mapsto z^*(\eta_q)$ (support, p. 3).

**Ce que l'upwind fait à un Dirac.** À vitesse constante $c$, le schéma est une marche aléatoire : à chaque pas, la
masse d'une cellule passe à la suivante avec la probabilité $\lambda = c\,\Delta t/\Delta z$. Il en découle :
- la moyenne avance exactement de $c\,t$ ;
- la variance croît de $|c|\,\Delta z\, t - c^2 \sum_n \Delta t_n^2$ (exact, test 4).

L'erreur sur la position est donc d'ordre $\sqrt{\Delta z}$ en distance de Wasserstein, ce qui est l'ordre optimal de
l'upwind (Delarue et Lagoutière, 2011 ; vitesses discontinues : Delarue, Lagoutière et Vauchelet, 2017). Sur un
moment d'une observable régulière, $E[T(z)] = T(\bar z) + \tfrac12 T''\,\mathrm{Var} + \dots$ : ordre 1.

**Distances au Dirac exact.** Dans le plan latent, pour chaque nuage :
- $W_1 = \sum_c m_c\, |c - z_q(t)|$ ;
- $W_2^2 = |\bar c - z_q(t)|^2 + \operatorname{tr}\operatorname{Cov}$.

Ces formules sont exactes et ne demandent aucun transport optimal. $W_2$ sépare la dérive numérique, d'ordre 1, de
la diffusion numérique, d'ordre 1/2.

### 5.1 Résultats à $N = 50$

Caractéristiques sur 1000 matériaux, volumes finis à $200 \times 80$ mailles sur 216 nuages. $\max_t$ des écarts ;
$W_1/\sigma$ de la loi de $T$ à $t = 1$ (le maximum en $t$ est atteint aux premiers instants, où $\sigma[T(t)]$ part
de 0).

| Conductivité | $\|\Delta E[T]\|$ contre la référence | apparié au complet | volumes finis contre caractéristiques | $W_1/\sigma$ à $t = 1$ | $\sum_q w_q W_1$ latent |
|---|---|---|---|---|---|
| complet, caractéristiques | 8,3e-5 | — | — | 0,12 | — |
| POD ($\nu$ entier), caractéristiques | 1,8e-3 | 1,9e-3 | — | 0,11 | — |
| POD, volumes finis, boîte commune | 1,6e-3 | 1,4e-3 | 2,3e-3 | 0,24 | 0,15 |
| POD, volumes finis, boîte par nuage | 1,3e-3 | 1,2e-3 | 1,9e-3 | 0,22 | 0,13 |
| variété $r = 48$, caractéristiques | 7,2e-5 | 2,8e-5 | — | 0,12 | — |
| variété $r = 14$, caractéristiques | 7,3e-5 | **2,3e-5** | — | 0,12 | — |
| variété $r = 14$, volumes finis, boîte commune | 2,6e-3 | 2,3e-3 | 2,3e-3 | 0,25 | 0,15 |
| variété $r = 14$, volumes finis, boîte par nuage | 2,2e-3 | 1,9e-3 | 1,9e-3 | 0,26 | 0,13 |

| Source | $\|\Delta E[T]\|$ contre la référence | apparié au complet | volumes finis contre caractéristiques | $W_1/\sigma$ à $t = 1$ | $\sum_q w_q W_1$ latent |
|---|---|---|---|---|---|
| complet, caractéristiques | 1,7e-5 | — | — | 0,0063 | — |
| POD ($\nu$ entier), caractéristiques | 7,4e-4 | 7,4e-4 | — | 0,010 | — |
| POD, volumes finis, boîte commune | 1,8e-3 | 1,8e-3 | 1,8e-3 | 0,078 | 0,13 |
| variété $r = 48$, caractéristiques | 2,0e-5 | 2,0e-5 | — | 0,0063 | — |
| variété $r = 2$, caractéristiques | 1,7e-5 | **1,6e-5** | — | 0,0063 | — |
| variété $r = 2$, volumes finis, boîte commune | 1,9e-3 | 1,8e-3 | 1,8e-3 | 0,064 | 0,14 |
| variété $r = 2$, volumes finis, boîte par nuage | 1,8e-3 | 1,8e-3 | 1,8e-3 | 0,057 | 0,13 |

*Figures : `resultats/liouville_variete_{conductivite,source}.png`. Le décodeur à 48 modes donne en volumes finis les
mêmes chiffres que celui à $r$ modes.*

**Lecture.**
1. **Par les caractéristiques, la variété atteint le plancher.** Contre la référence, son erreur est celle du modèle
   complet aux mêmes nœuds. L'écart apparié (2,3e-5 et 1,6e-5) est 80 fois (conductivité) et 45 fois (source) sous
   celui de la POD, et sous l'IC de la référence.
2. **En volumes finis, tout se vaut** : POD, variété à 48 ou à $r$ modes donnent 1,8e-3 à 2,3e-3, soit 100 fois
   l'erreur de réduction de la variété. C'est l'erreur des volumes finis seule (dernière colonne), et elle ne dépend
   pas du modèle réduit. On retrouve les chiffres de `main_liouville.py` (1,8e-3 en source, 1,9e-3 en conductivité à
   $200 \times 80$) et du README (POD en volumes finis : 1,8e-3 et $W_1/\sigma$ = 4,2 en source).
3. **La loi de $T$ souffre davantage.** La diffusion numérique élargit chaque nuage, donc la loi de $T$ : $W_1/\sigma$
   vaut 10 fois celui des caractéristiques en source à $t = 1$, et environ 1 à $t = 0{,}1$.
4. **La boîte par nuage gagne 15 à 20 % en conductivité** (2,3e-3 → 1,9e-3), où les matériaux extrêmes de la
   gaussienne étirent la boîte commune, et 3 à 8 % en source. La masse au bord reste négligeable : $10^{-12}$ au pire
   en source et, en conductivité, $10^{-14}$ une fois pondérée.

### 5.2 Convergence des volumes finis

64 nuages (grille $4^3$), de $50 \times 20$ à $400 \times 160$ mailles, contre les caractéristiques de la même
dynamique (`--convergence`) :

| | $50 \times 20$ | $100 \times 40$ | $200 \times 80$ | $400 \times 160$ | ordre |
|---|---|---|---|---|---|
| source, variété $r = 2$, boîte commune : $\max_t \|\Delta E[T]\|$ | 7,0e-3 | 3,6e-3 | 1,8e-3 | 9,3e-4 | **0,97** |
| — $\max_t \sum_q w_q W_1$ latent | 0,28 | 0,19 | 0,13 | 0,095 | **0,53** |
| conductivité, variété $r = 14$, boîte par nuage : $\max_t \|\Delta E[T]\|$ | 7,4e-3 | 3,8e-3 | 2,0e-3 | 1,0e-3 | **0,95** |
| — $\max_t \sum_q w_q W_1$ latent | 0,27 | 0,18 | 0,13 | 0,090 | **0,53** |

Les ordres sont ceux de la théorie : 1 sur les moments, 1/2 en Wasserstein (Delarue et Lagoutière, 2011). En boîte
commune, la conductivité converge un peu moins vite (0,92 et 0,59) ; $W_1/\sigma$ de la loi de $T$ converge à
l'ordre 0,4 à 0,7. Pour descendre à l'erreur de réduction de la variété (2e-5) à l'ordre 1, il faudrait raffiner
50 fois dans chaque direction depuis $400 \times 160$. Le coût par nuage, déjà de 3 à 5 s à $400 \times 160$,
serait multiplié par $50^3$ : plusieurs jours par nuage.

## 6. Bilan d'erreur ($N = 50$, $\max_t |\Delta E[T(t)]|$)

| Source d'erreur | conductivité | source |
|---|---|---|
| bruit de la référence (IC à 95 %) | 9,7e-5 | 2,8e-5 |
| discrétisation (modèle discret contre continu, §3) | 1,5e-4 | 1,5e-4 |
| grille de matériaux (contre la quadrature exacte, §4) | 1,7e-8 | $10^{-15}$ |
| réduction, POD | 1,9e-3 | 7,4e-4 |
| réduction, variété à $r$ modes (apparié) | 2,3e-5 | 1,6e-5 |
| volumes finis $200 \times 80$ (contre les caractéristiques) | 1,9e-3 à 2,3e-3 | 1,8e-3 |

**Lecture.**
- **Avec les caractéristiques, la variété n'est plus la source d'erreur.** Elle est sous le bruit de la référence,
  et le maillage domine contre le problème continu.
- **Avec les volumes finis, ce sont eux qui dominent**, de 10 à 100 fois.

## 7. Coûts : quand la réduction rapporte-t-elle ?

`main_vitesses.py`, sur la même machine (8 cœurs) : minimum de 5 exécutions à chaud, compilation JAX à part. Partage
hors ligne / en ligne : Benner, Gugercin et Willcox (2015). Les maillages vont de $N + 1 = 51$ à $1632$.

Au-delà de $N = 50$, il n'y a pas de décodeur entraîné. On prend donc un réseau non entraîné de même taille :
- $r(N)$ est prolongé en $N^{0{,}71}$ en conductivité, et reste à 2 en source ;
- le coût d'une évaluation du champ latent ne dépend pas de l'entraînement, mais leur nombre si : le réseau entraîné
  en demande 1,4 à 2,3 fois plus. Le coût de l'EDO latente est donc ramené au nombre d'évaluations du réseau entraîné
  à $N = 50$. Exception : à $N = 1631$ en source, le réseau non entraîné devient raide (13 630 évaluations, facteur
  0,11), d'où le décrochage de la variété à ce maillage.

L'entraînement est prolongé par le coût mesuré d'une itération d'Adam, puis en $N^2$ au-delà de $N = 407$.

| Conductivité, par matériau | $N = 50$ | 101 | 203 | 407 | 815 | 1631 |
|---|---|---|---|---|---|---|
| complet exact (diagonalisation dense) | 0,52 ms | 2,3 ms | 12 ms | 64 ms | 0,45 s | 3,0 s |
| complet, BDF creux (un matériau à la fois) | 17 ms | 21 ms | 28 ms | 28 ms | 36 ms | 47 ms |
| variété + Galerkin | 15 ms | 21 ms | 29 ms | 43 ms | 69 ms | 0,14 s |
| volumes finis, un nuage ($200 \times 80$) | 1,3 s | 0,89 s | 1,2 s | 1,8 s | 2,7 s | 4,9 s |
| hors ligne : entraînement | 19 min | 39 min | 73 min | 2,8 h | 11 h | 45 h |

En source ($r = 2$), la variété coûte 9,5, 11, 13, 19, 25 et 51 ms, contre 16, 18, 20, 25, 31 et 41 ms pour le BDF
creux. Figures : `resultats/vitesses_{conductivite,source}.png`.

**Lecture.**
1. **Le complet exact coûte 0,5 à 0,8 ms à $N = 50$**, mais il croît en $N^3$. Le BDF creux coûte de 16 à 47 ms, presque
   sans dépendre de $N$ : son coût est celui de l'intégrateur à chaque pas, l'arithmétique en $O(N)$ ne comptant
   pas encore.
2. **La variété ne rapporte pas en ligne**, car sans hyper-réduction elle coûte $O(Nr)$ par évaluation.
   - Elle ne passe devant le complet exact qu'au-delà de $N \approx 330$ en conductivité et 200 en source.
   - Devant le BDF creux : en conductivité, 11 % moins chère à $N = 50$, à égalité à 101, puis derrière, car $r$
     croît avec $N$ ; en source, où $r = 2$, moins chère de 41 % à $N = 50$ et de 17 % à 815.
   - Contre le meilleur des deux complets, elle ne gagne qu'en source, de 4 à 25 % entre $N \approx 200$ et 815.
     L'entraînement n'y est remboursé qu'après 1 à 6 millions de matériaux.
3. **Les volumes finis coûtent 0,7 à 5 s par nuage**, 2 à 3 ordres de grandeur au-dessus du reste.
4. **Le gain vient de la quadrature.** Pour obtenir $E[T(t)]$ à la précision de la référence (IC 9,7e-5), il faut
   $2^{20}$ tirages Monte Carlo, soit 9 min de modèle complet. Les $10^3$ nœuds de la grille suffisent : 0,5 s, et une
   erreur de 1,7e-8. C'est 1000 fois moins d'évaluations, pour le complet comme pour le réduit.
5. **Pour que la réduction rapporte**, il faudrait une hyper-réduction du décodeur, avec un coût en $O(r)$ par
   évaluation (Chaturantabut et Sorensen, 2010), ou un problème dont la résolution complète coûte bien plus que
   $O(N)$ par pas (2D, 3D).

## 8. Maillages $N = 74$ et $101$ : état

| | $N = 74$ | $N = 101$ |
|---|---|---|
| Monte Carlo de `main.py` (500 tirages BDF) | fait | fait |
| nombre de modes et erreur de discrétisation (§2, §3) | fait | fait |
| référence à $2^{20}$ tirages | PlaFRIM | PlaFRIM |
| décodeurs à $r$ modes (conductivité $r = 19$ et 23, source $r = 2$) | PlaFRIM | PlaFRIM |
| Liouville sur la variété (`main_liouville_variete.py --N …`) | après les deux précédents | idem |

La chaîne de tâches, avec ses dépendances, est dans [`plafrim/README.md`](../plafrim/README.md). En local, sur
8 cœurs, ces calculs prendraient une dizaine d'heures.

## 9. Bilan

- **Nombre de modes.** Le seuil est le bruit mesuré des clichés, et c'est l'erreur de discrétisation qui le fixe :
  $r = 14$, 19, 23 modes corrigés en conductivité quand le maillage s'affine, $r = 2$ en source. Contre le problème
  continu, les décodeurs à $r$ modes valent ceux qui corrigent tout le complément : le reste n'est que du bruit.
- **Matériaux latents.** La gaussienne tronquée et normalisée ($a = 4{,}5$, $k = 10$) donne les moments à $10^{-8}$
  près en conductivité, mais la loi de $T$ y est 10 fois moins juste qu'avec le QMC. En source, la loi uniforme exacte
  sur une grille dilatée donne des moments exacts.
- **Volumes finis upwind sur la variété.** Ils marchent : chaque nuage est décodé avec son matériau, la masse est
  conservée à $10^{-14}$, et les ordres 1 (moments) et 1/2 (Wasserstein) sont ceux de la théorie. Mais leur erreur,
  2e-3 à $200 \times 80$, vaut 100 fois l'erreur de réduction de la variété, et elle ne dépend pas du modèle réduit :
  ils ne montrent pas ce que la variété apporte. Avec un état initial fixé, les caractéristiques sont exactes, et ce
  sont elles qui le montrent.
- **Bilan d'erreur.** Par les caractéristiques, la variété est sous le bruit de la référence ; contre le problème
  continu, c'est le maillage qui domine à $N = 50$.
- **Coûts.** En ligne, sans hyper-réduction, le réduit ne bat le meilleur des deux complets qu'en source (4 à 25 %
  entre $N \approx 200$ et 815), et l'entraînement n'y est remboursé qu'après 1 à 6 millions de matériaux. Le gain de
  temps vient de la grille de matériaux ($10^3$ nœuds au lieu de $2^{20}$ tirages), dont le complet profite autant.

## 10. Reproduire

```bash
python3 main.py --N 74 && python3 main.py --N 101            # Monte Carlo de production aux autres maillages
python3 main_modes.py                                         # modes au seuil du bruit, erreur de discrétisation
python3 main_variete.py --cas conductivite --modes 14 --pertes complete   # décodeur à r modes (≈ 20 min)
python3 main_modes.py --decodeurs                             # r modes contre tout le complément, contre le continu
python3 validation/valid_liouville_variete.py                 # 7 tests (≈ 15 s)
python3 main_liouville_variete.py --cas source --quadrature --convergence   # ≈ 40 min (conductivité : ≈ 55 min)
python3 main_vitesses.py                                      # coûts hors ligne et en ligne
```

| Fichier | Rôle |
|---|---|
| [`main_modes.py`](../main_modes.py) | spectres, bruits mesurés, seuils, angles de Wedin, erreur de discrétisation, comparaison des décodeurs |
| [`main_liouville_variete.py`](../main_liouville_variete.py) | grille, caractéristiques, volumes finis par nuage, erreurs, études, bilan, figure |
| [`main_vitesses.py`](../main_vitesses.py) | coûts hors ligne et en ligne, seuil de rentabilité |
| [`presentation/liouville_variete.pdf`](../presentation/liouville_variete.pdf) | présentation (figures : `presentation/figures_liouville_variete.py`) |
| [`reduction/liouville.py`](../reduction/liouville.py) | `MateriauxLatents.grille`, `VolumesFinisNuages` |
| [`validation/valid_liouville_variete.py`](../validation/valid_liouville_variete.py) | tests élémentaires |

## Références

- A. Iollo, *Réduction d'incertitude par l'équation de Liouville*, support de cours, p. 2–3.
- F. Delarue, F. Lagoutière, Probabilistic analysis of the upwind scheme for transport equations, *Arch. Ration.
  Mech. Anal.* 199:229–268, 2011.
- F. Delarue, F. Lagoutière, N. Vauchelet, Convergence order of upwind type schemes for transport equations with
  discontinuous coefficients, *J. Math. Pures Appl.* 108:918–951, 2017.
- G. W. Stewart, J.-G. Sun, *Matrix Perturbation Theory*, Academic Press, 1990.
- P.-Å. Wedin, Perturbation bounds in connection with singular value decomposition, *BIT* 12:99–111, 1972.
  <https://doi.org/10.1007/BF01932678>
- M. Gavish, D. L. Donoho, The optimal hard threshold for singular values is $4/\sqrt3$, *IEEE Trans. Inf. Theory*
  60(8):5040–5053, 2014. <https://doi.org/10.1109/TIT.2014.2323359>
- A. Quarteroni, A. Manzoni, F. Negri, *Reduced Basis Methods for Partial Differential Equations*, Springer, 2016.
  <https://doi.org/10.1007/978-3-319-15431-2>
- L. N. Trefethen, J. A. C. Weideman, The exponentially convergent trapezoidal rule, *SIAM Review* 56(3):385–458,
  2014. <https://doi.org/10.1137/130932132>
- A. B. Owen, Scrambled net variance for integrals of smooth functions, *Ann. Statist.* 25:1541–1562, 1997.
- S. Chaturantabut, D. C. Sorensen, Nonlinear model reduction via discrete empirical interpolation, *SIAM J. Sci.
  Comput.* 32(5):2737–2764, 2010. <https://doi.org/10.1137/090766498>
- P. J. Roache, *Verification and Validation in Computational Science and Engineering*, Hermosa, 1998.
- P. Benner, S. Gugercin, K. Willcox, A survey of projection-based model reduction methods for parametric dynamical
  systems, *SIAM Review* 57(4):483–531, 2015. <https://doi.org/10.1137/130932715>
