# Encodeur-décodeur non linéaire et Galerkin sur la variété : explications détaillées

*Partie 2, étape 2 du projet : équation de la chaleur 1D à conductivité **ou** source aléatoire.*

Ce document accompagne la présentation
[`presentation/reduction_non_lineaire.pdf`](../presentation/reduction_non_lineaire.pdf). Il la suit diapositive par
diapositive et explique :
- chaque choix, et pourquoi on l'a fait ;
- chaque calcul, pas à pas ;
- l'origine de chaque chiffre ;
- ce qu'il faut en retenir.

À la fin, les questions qu'on peut poser à l'oral, avec leurs réponses. La note
[`reduction_non_lineaire.md`](reduction_non_lineaire.md) en est la version courte de référence (tous les tableaux).
Le cadre (modèle, POD, sous-espace actif, Liouville réduite) est dans [`reduction_lineaire.md`](reduction_lineaire.md)
et dans le support d'Iollo.

Code : [`reduction/variete.py`](../reduction/variete.py) (décodeur, perte, entraînement, Galerkin),
[`main_variete.py`](../main_variete.py) (évaluation et Liouville), [`validation/valid_variete.py`](../validation/valid_variete.py)
(tests), [`presentation/figures_variete.py`](../presentation/figures_variete.py) (figures ci-dessous).

---

## Sommaire

| § | Diapositive | Ce qu'on y explique |
|---|---|---|
| 0 | — | Notations et trois faits sur $A(\nu)$ |
| 1 | Point de départ | Pourquoi changer de réduit |
| 2 | Mesures | Pourquoi un autoencodeur seul ne suffit pas, et pourquoi donner $\nu$ au décodeur |
| 3 | Le décodeur | L'architecture, ses cinq propriétés et leurs preuves |
| 4 | Pourquoi pas une U-Net | Les architectures écartées |
| 5 | Galerkin sur la variété | D'où vient $\dot z = J^+ f$, et sa mise en œuvre |
| 6 | Cohérence (1) | Flot de gradient, stabilité, lemme de Céa, erreur sur $T^*$ |
| 7 | Cohérence (2) | La borne a posteriori, démontrée et commentée |
| 8 | Données et perte | Les données exactes et chaque terme de la perte |
| 9 | Entraînement | Lots sans biais, Adam puis L-BFGS, PlaFRIM |
| 10 | Validation | Ce que chaque test vérifie |
| 11 | Erreur sur le test | Comment lire les tableaux |
| 12 | Plan latent, n° 429 | Le pire matériau |
| 13 | Borne et Céa sur le test | Pourquoi la borne est presque exacte pour la POD |
| 14 | Liouville | Caractéristiques, plancher de quadrature, écarts appariés |
| 15 | Bilan et suite | Ce qui reste à faire |
| 16 | — | Questions probables et réponses |
| 17 | — | Reproduire |

---

## 0. Notations et trois faits sur $A(\nu)$

| Symbole | Sens |
|---|---|
| $N = 50$, $h = 1/51$ | nœuds intérieurs, pas d'espace |
| $\nu \in \mathbb R^3$ | matériau : $k_m \sim \mathrm{LogN}(0, 0{,}3^2)$ (conductivité) **ou** $s_m \sim \mathcal U(0{,}5\,; 1{,}5)$ (source), par zone |
| $\dot u = A(\nu)\,u + b(\nu) =: f_\nu(u)$ | modèle complet semi-discret (différences finies conservatives) |
| $u_0 = \sin(\pi x)$, $u^*_\nu = -A^{-1} b$ | état initial (le même pour tous les matériaux), équilibre |
| $\langle u, v\rangle_h = h\,u^\top v$ | produit scalaire discret, $\approx \int_0^1 u v\,dx$ |
| $\lVert v\rVert_E^2 = \langle v, -Av\rangle_h$ | norme d'énergie, $\approx \int_0^1 k\,v_x^2\,dx$ |
| $\lVert r\rVert_{E^*}^2 = \langle r, (-A)^{-1} r\rangle_h$ | norme duale de la norme d'énergie |
| $T(u) = \langle 1, u\rangle_h = h\sum_i u_i$ | observable : température moyenne (trapèzes, `temperature_moyenne`) |
| $\bar u$, $V$, $\bar V$ | moyenne des clichés, 2 premiers modes POD, 48 autres modes POD |
| $z = V^\top(u - \bar u) \in \mathbb R^2$, $q = \bar V^\top(u - \bar u) \in \mathbb R^{48}$ | coordonnées latentes et « fines » ; $u = \bar u + Vz + \bar V q$ exactement |
| $p(\nu)$ | matériau normalisé : $\log k / 0{,}3$ ou $(s - 1)/0{,}289$ |
| $D(z; \nu) = \bar u + Vz + \bar V N_\theta(z, p(\nu))$ | décodeur conditionné |
| $J = \partial_z D$ ($50 \times 2$), $J^+ = (J^\top J)^{-1} J^\top$, $\Pi = J J^+$ | jacobienne, pseudo-inverse, projecteur sur le plan tangent |
| $g(z, \nu) = J^+ f_\nu(D(z; \nu))$ | vitesse latente de Galerkin |
| $r = (I - \Pi)\, f_\nu(D(z;\nu))$ | résidu (la part de la vitesse que la variété ne peut pas suivre) |
| $\Psi_\nu(u) = \tfrac12\langle u, -Au\rangle_h - \langle b, u\rangle_h$ | énergie |

**Fait 1 : $A(\nu)$ est symétrique définie négative.** Avec les conductivités $k_{i+1/2}$ prises au milieu des mailles
et $u_0 = u_{N+1} = 0$ :
$$
(Au)_i = \frac{k_{i+1/2}(u_{i+1} - u_i) - k_{i-1/2}(u_i - u_{i-1})}{h^2},
\qquad u^\top(-A)u = \frac1{h^2}\sum_{i=0}^{N} k_{i+1/2}\,(u_{i+1} - u_i)^2 > 0 \ \text{ si } u \neq 0 .
$$
Le coefficient $k_{i+1/2}$ relie $u_i$ et $u_{i+1}$ des deux côtés : $A$ est symétrique. D'où
$\lVert v\rVert_E^2 = \sum_i k_{i+1/2}\big(\tfrac{v_{i+1} - v_i}{h}\big)^2 h \approx \int k\,v_x^2$.

**Fait 2 : ses valeurs propres vont de $\approx -\pi^2 k$ à $\approx -4k/h^2$.** Pour $k = 1$,
$\lambda_j = -\tfrac{4}{h^2}\sin^2\tfrac{j\pi h}{2}$ : de $-\pi^2 \approx -9{,}87$ (mode lent) à
$-4/h^2 \approx -10^4$ (mode à l'échelle de la maille). Le rapport $10^3$ rend le système raide, et c'est ce
facteur $10^4$ qui justifie la norme d'énergie dans la perte (§8).

**Fait 3 : les deux normes sont duales.** Pour tous $e$, $r$ :
$$
\langle r, e\rangle_h = h\,\big((-A)^{-1/2} r\big)^\top\big((-A)^{1/2} e\big) \le \lVert r\rVert_{E^*}\,\lVert e\rVert_E
\qquad\text{(Cauchy-Schwarz)}.
$$
Cette inégalité sert deux fois : pour l'erreur sur $T^*$ (§6) et pour la borne a posteriori (§7).

---

## 1. Point de départ (diapositive « Point de départ »)

**Ce que dit la diapositive.** Le réduit linéaire (POD à $d_u = 2$, sous-espace actif à $d_\nu = 2$, Galerkin) fait
2,2 % d'erreur relative en moyenne et 22 % au pire en conductivité, 1,2 % et 4,5 % en source, sur 100 matériaux
jamais vus. Dans la Liouville réduite, c'est lui qui fait l'essentiel de l'erreur.

**Comment lire les trois lignes « Liouville ».** On propage la loi de $T(t)$ par les caractéristiques, aux mêmes
$Q = 2^8$ nœuds de quadrature pour tous les modèles, et on compare au Monte Carlo à $2^{20}$ tirages du modèle complet
(§14 pour le détail).
- **Plancher : le modèle complet aux mêmes nœuds.** Lui n'a aucune erreur de modèle ; son écart à la référence
  ($6{,}6\cdot10^{-5}$ et $1{,}7\cdot10^{-5}$) est l'erreur de quadrature à 256 nœuds, plus le bruit de la
  référence. Aucun réduit ne peut faire durablement mieux à $Q = 2^8$.
- **POD + Galerkin : $1{,}2\cdot10^{-3}$ et $7{,}4\cdot10^{-4}$.** C'est 18 et 43 fois le plancher : l'erreur vient
  du réduit, pas de la quadrature.
- **PINN : $1{,}2\cdot10^{-4}$ et $6{,}5\cdot10^{-5}$.** Il était le meilleur réduit, mais il n'a pas de plan latent :
  il donne $u(x, t; \nu)$ directement, sans variables $z$ dans lesquelles transporter une densité.

**D'où viennent ces chiffres.** `main_liouville_pinn.py` et `main_variete.py` (mêmes nœuds, même référence) ; ils sont
dans le README et dans la note.

**Les questions de l'étape.** Elles viennent de la demande initiale : quel encodeur-décodeur non linéaire (une U-Net
par exemple) ? Entraîné sur quoi, avec quelle perte ? Faire ensuite la Galerkin dans l'espace latent a-t-il un sens ?

---

## 2. Mesures : il manque une dimension, pas de la courbure (diapositive « Mesures »)

**Ce que dit la diapositive.** Avant de choisir une architecture, on a mesuré l'erreur de **reconstruction**
$D(E(u))$ de six candidats à $d_u = 2$, sur les trajectoires exactes des matériaux de test. Un autoencodeur non
linéaire ne fait pas mieux que la POD. Donner le matériau au décodeur divise l'erreur par 25 à 100.

### 2.1 Les six candidats, un par un

| Candidat | Ce qu'il fait | Ce qu'il mesure |
|---|---|---|
| POD, 2 modes | $D(E(u)) = \bar u + VV^\top(u - \bar u)$ | la référence linéaire |
| autoencodeur non linéaire 50-64-64-**2**-64-64-50 | encodeur et décodeur sont des perceptrons, goulot de 2 neurones, perte $L^2$ | ce qu'apporte la non-linéarité seule |
| meilleure correction dans le plan POD, $E[q \mid z]$ | $D(z) = \bar u + Vz + \bar V\,E[q \mid z]$, l'espérance conditionnelle estimée par plus proches voisins | la meilleure correction *possible* qui ne dépend que de $z$ |
| POD, 3 modes | une dimension latente de plus | ce que vaut une dimension de plus |
| base POD propre à chaque matériau, 2 modes | pour chaque $\nu$ de test, la POD de *sa* trajectoire | la meilleure base linéaire qui dépendrait de $\nu$ |
| correction conditionnée $\bar u + Vz + \bar V N(z, \nu)$ | le décodeur retenu, entraîné avec la perte $L^2$ seule | ce qu'apporte le matériau |

Chaque entraînement a duré environ 30 s. Ce sont des essais préliminaires, faits avant le plan, avec des scripts
d'essai qui ne sont pas dans le dépôt : le tableau n'est pas reproductible par une commande du dépôt (la diapositive
le dit).

### 2.2 Pourquoi l'autoencodeur retombe sur la POD

L'état $u(t; \nu)$ dépend de **quatre** paramètres : $t$, $\nu_1$, $\nu_2$, $\nu_3$. L'ensemble des états possibles
est donc une famille à quatre paramètres dans $\mathbb R^{50}$. Un décodeur $D : \mathbb R^2 \to \mathbb R^{50}$,
linéaire ou non, n'a qu'une image de dimension 2 : une surface. La non-linéarité permet de **courber** la surface,
pas d'en augmenter la dimension.

Une surface courbe ne bat le plan POD que si les données se concentrent près d'une surface courbe. Autrement dit, que
si les coordonnées fines $q$ sont presque une fonction des coordonnées latentes $z$. C'est exactement ce que mesure la
ligne $E[q \mid z]$.
- Pour un encodeur POD fixé, le meilleur décodeur possible est $D(z) = \bar u + Vz + \bar V\,E[q \mid z]$ :
  l'espérance conditionnelle minimise l'erreur quadratique parmi toutes les fonctions de $z$.
- Son erreur, $E\lVert q - E[q \mid z]\rVert^2$, est la variance de $q$ parmi les états qui ont le même $z$ (mêmes
  coordonnées latentes, mais d'autres $(t, \nu)$).
- Mesure : $1{,}6\cdot10^{-2}$ contre $1{,}8\cdot10^{-2}$ pour la POD en conductivité. Il n'y a presque rien à
  gagner : au-dessus d'un même $z$, les états diffèrent vraiment.

L'autoencodeur libre (encodeur non linéaire aussi) aurait pu trouver un meilleur paramétrage de dimension 2. Il ne l'a
pas trouvé : il retombe exactement sur l'erreur de la POD.

**Il manque une dimension, pas de la courbure.** Ce n'est pas une barrière de Kolmogorov : il n'y en a pas ici, les
valeurs singulières décroissent vite (note linéaire, §3.3). La POD à 3 modes divise d'ailleurs l'erreur par 4 et 8.

### 2.3 Pourquoi donner $\nu$ au décodeur règle le problème

À matériau fixé, la trajectoire $t \mapsto u(t; \nu)$ est une **courbe** (une famille à un paramètre). Sa trace
$t \mapsto z(t; \nu)$ dans le plan POD est une courbe qui ne se recoupe pas : $z_1$ croît strictement le long de
chaque trajectoire, de $-3{,}9$ vers l'équilibre (vérifié pour les 100 matériaux de test des deux cas). Pour $\nu$
connu, $z$ détermine donc l'instant, donc l'état, donc $q$. Il existe une fonction exacte $q = Q(z, \nu)$ sur les
données : le réseau $N_\theta(z, p(\nu))$ n'a plus qu'à l'apprendre.

C'est légitime pour la Liouville. Le support transporte la loi jointe de $(z_u, \eta)$, avec un matériau fixe en temps :
chaque nuage de la Liouville est attaché à un nœud $\nu_q$ connu. Pendant la phase en ligne, on ne décode jamais un
$z$ sans savoir de quel matériau il vient.

Gain mesuré : $6{,}3\cdot10^{-4}$ contre $1{,}8\cdot10^{-2}$ (÷ 29) en conductivité, $1{,}1\cdot10^{-4}$ contre
$8{,}7\cdot10^{-3}$ (÷ 79) en source, et ÷ 26 et ÷ 107 sur les équilibres : d'où « 25 à 30 » et « 80 à 100 ».

**Pourquoi pas une base qui dépend de $\nu$.** La base POD propre à chaque matériau, la meilleure base linéaire
possible pour ce matériau, fait $2{,}1\cdot10^{-3}$, 3 fois plus que la correction conditionnée. La trajectoire d'un
matériau n'est pas dans un plan, elle est courbe : à $\nu$ fixé, c'est cette fois la courbure qui compte, et le réseau
la représente.

**L'exception.** Le maximum de la correction conditionnée en conductivité ($3{,}5\cdot10^{-2}$) vient d'un seul
matériau de test (n° 429, §12) ; le suivant est à $4{,}3\cdot10^{-3}$.

---

## 3. Le décodeur (diapositive « Le décodeur : la POD corrigée, conditionnée par le matériau »)

$$
z = E(u) = V^\top(u - \bar u), \qquad D(z; \nu) = \bar u + Vz + \bar V\, N_\theta\big(z, p(\nu)\big).
$$

### 3.1 Les morceaux

- **$\bar u$, $V$, $\bar V$ : la POD de l'étape linéaire**, calculée sur les clichés des 400 matériaux
  d'apprentissage de `main.py` (51 instants chacun). $(V, \bar V)$ est une base orthonormée complète de
  $\mathbb R^{50}$ : $V$ = les 2 premiers modes, $\bar V$ = les 48 autres. On reprend exactement les mêmes $\bar u$ et
  $V$ que `ModelePOD` : même plan latent que la POD.
- **L'encodeur reste linéaire** : c'est la projection POD. Toute la non-linéarité est dans le décodeur, et $\nu$
  n'entre que dans le décodeur.
- **Le réseau $N_\theta$** : un perceptron $5 \to 64 \to 64 \to 64 \to 48$, activation tanh, soit
  $5\cdot64 + 64 + 2\,(64\cdot64 + 64) + 64\cdot48 + 48 = 11\,824$ paramètres.
  - Entrées : $z$ centré réduit (moyenne et écart-type sur les clichés d'apprentissage) et $p(\nu)$. $p(\nu)$ est la
    normalisation du PINN (`loi_jax`) : $p = \log k / 0{,}3$ en conductivité, $p = (s - 1)/0{,}289$ en source
    ($0{,}289 = 1/\sqrt{12}$, l'écart-type de la loi uniforme). Les cinq entrées sont ainsi d'ordre 1.
  - Sorties : multipliées par l'écart-type $\sigma_j$ de chaque coefficient $q_j$ sur les données. Le réseau prédit
    donc $q_j/\sigma_j$, d'ordre 1, et les modes fins, de petite amplitude, ne reçoivent que de petites corrections.
- **La largeur 64 × 3 n'a pas été optimisée.** C'est un choix raisonnable : 11 824 paramètres pour 40 800 clichés de
  48 coefficients, entraînés en quelques minutes sur un processeur.

### 3.2 Les cinq propriétés, avec leurs preuves

1. **$E(D(z; \nu)) = z$ pour tout $\nu$.** En effet
   $E(D(z;\nu)) = V^\top(Vz + \bar V N) = V^\top V z + V^\top\bar V N = z$, car $V^\top V = I$ et
   $V^\top\bar V = 0$. Conséquences :
   - le plan latent est celui de la POD, pour tous les matériaux ;
   - l'état initial latent $z_0 = E(u_0)$ est le même pour tous les matériaux, puisque $u_0$ l'est ;
   - les nuages de la Liouville et les figures se comparent directement à ceux de la POD.
2. **Le décodeur est une immersion partout** : sa jacobienne $J = V + \bar V\,\partial_z N$ est de rang 2 en tout
   point. Avec $V^\top V = I$, $\bar V^\top\bar V = I$ et $V^\top\bar V = 0$ :
   $$J^\top J = V^\top V + V^\top\bar V\,\partial_z N + \partial_z N^\top\bar V^\top V + \partial_z N^\top\bar V^\top\bar V\,\partial_z N = I + \partial_z N^\top\partial_z N \succeq I.$$
   $J^\top J$ est toujours inversible et ses valeurs propres valent au moins 1 : la Galerkin (§5) est définie partout,
   même loin des données, et jamais mal conditionnée par le bas. Un autoencodeur quelconque ne le garantit pas : sa
   jacobienne peut perdre du rang.
3. **Le modèle contient la POD.** Si $N \equiv 0$, $D = \bar u + Vz$ : c'est la POD, et la Galerkin redonne la
   Galerkin POD (§5). La dernière couche du réseau est initialisée à zéro (les autres par la loi de Glorot
   [Glorot & Bengio, 2010]) : à l'itération 0, le modèle **est** la POD. L'entraînement ne peut donc que l'améliorer
   sur les données, et le test « $N \equiv 0$ » vérifie le code contre la Galerkin POD existante (§10).
   - La dernière couche nulle ne bloque pas l'apprentissage. Au premier pas, seule la dernière couche reçoit un gradient
     non nul (les activations cachées ne sont pas nulles). Dès le pas suivant, les autres couches en reçoivent aussi.
4. **tanh est $C^\infty$ et bornée.**
   - La Galerkin demande que $g(z, \nu)$ soit lipschitzien en $z$ : c'est le théorème de Cauchy-Lipschitz. Or $g$
     contient $J$, la dérivée du réseau.
   - Newton (pour les équilibres) et le BDF (jacobienne du champ) demandent $\partial_z g$, donc les dérivées secondes
     du réseau.
   - Avec ReLU, $J$ serait constante par morceaux et discontinue, et les dérivées secondes nulles presque partout.
   - Une fonction bornée empêche aussi la correction d'exploser hors des données.
5. **Le matériau n'est pas réduit** ($d_\nu = M = 3$), comme pour le PINN. L'étape linéaire montrait un plateau
   dû au sous-espace actif à $d_\nu = 2$. Ici le matériau entier ne coûte rien : trois entrées de plus pour le réseau.
   Le transport reste à 2 dimensions par nuage : $\nu_q$ est une étiquette fixe, pas une variable transportée.

### 3.3 L'idée, et à qui on la doit

Le décodeur prédit les **fines échelles** (modes POD 3 à 50, rangés par énergie décroissante) à partir des **grosses**
($z$) et du matériau. C'est l'idée de la Galerkin non linéaire [Marion & Temam, 1989] : les petites échelles sont
« asservies » aux grandes par une fonction $q = \Phi(z)$ (variété inertielle approchée). Ici, $\Phi$ dépend aussi de
$\nu$. PROM-ANN [Barnett, Farhat & Maday, 2023] corrige aussi la POD par un réseau sur le complément orthogonal, mais
sans conditionnement : à $d_u = 2$, cela retomberait sur la ligne $E[q \mid z]$ du §2.

---

## 4. Pourquoi pas une U-Net, ni un autoencodeur convolutif (diapositive « Pourquoi pas une U-Net »)

**U-Net** [Ronneberger et al., 2015]. C'est un encodeur-décodeur convolutif dont les connexions de saut envoient les
traits de chaque niveau de l'encodeur au niveau correspondant du décodeur. C'est excellent pour la segmentation
d'images. Mais ces sauts **contournent le goulot** [Falck et al., 2022] : le décodeur reçoit des informations sur $u$
qui ne passent pas par $z$.
- Pendant la Galerkin, on ne dispose que de $z(t)$ : $u(t)$ est précisément ce qu'on cherche. Les traits sautés
  n'existent pas.
- Une U-Net sans ses sauts n'est plus qu'un autoencodeur convolutif.

**Autoencodeur convolutif** [Lee & Carlberg, 2020]. C'est la référence des réduits sur variétés non linéaires. Il est
conçu pour :
- les grands maillages : les convolutions partagent les poids, donc peu de paramètres pour un grand $N$ ;
- le transport (chocs, fronts qui se déplacent). Les espaces linéaires y sont mauvais (barrière de Kolmogorov) et
  l'invariance par translation des convolutions y aide.

Ici, rien de tout cela :
- $N = 50$ ;
- les interfaces sont fixes, $x = 1/3$ et $2/3$ : il n'y a pas d'invariance par translation ;
- pas de transport, pas de barrière ;
- surtout, sans le matériau, **aucun** décodeur ne bat la POD à $d_u = 2$ (§2), convolutif ou non.

**Base qui dépend du matériau**, $D = \bar u(\nu) + V(\nu)\,z$, par interpolation de bases [Amsallem & Farhat, 2008].
Même sa borne idéale (la POD propre à chaque matériau) fait 3 fois moins bien que la correction conditionnée. Et
chaque matériau aurait son propre plan latent et son propre $z_0$ : les nuages ne se comparent plus.

**Ce qu'on garde de l'U-Net : du grossier vers le fin.** La structure multi-échelle de l'U-Net est présente, mais dans
la base POD : $z$ porte les grosses échelles, le réseau ajoute les fines. Pour un grand maillage, on garderait cette
pré-réduction POD avant le réseau, comme POD-DL-ROM [Fresca & Manzoni, 2022], au lieu de mettre un réseau sur
$u \in \mathbb R^N$.

---

## 5. Galerkin sur la variété (diapositive « Galerkin sur la variété »)

$$
\dot z = g(z, \nu) = J^+ f_\nu\big(D(z; \nu)\big), \qquad J^+ = (J^\top J)^{-1} J^\top .
$$

### 5.1 D'où vient la formule

On cherche $z(t)$ tel que $D(z(t); \nu) \approx u(t)$. En dérivant, $\frac{d}{dt}D(z(t)) = J\dot z$. Le modèle complet
dit que la vitesse vaut $f_\nu(u)$. On remplace $u$ par $D(z)$ et on demande que $J\dot z$ soit le plus près
possible de $f_\nu(D(z))$ :
$$
\dot z = \arg\min_{w \in \mathbb R^2} \lVert J w - f_\nu(D(z))\rVert_h^2
\ \Longrightarrow\ J^\top J\, w = J^\top f \ \Longrightarrow\ \dot z = J^+ f .
$$
Ce sont les équations normales des moindres carrés ; $J^\top J \succeq I$ (§3.2) les rend toujours inversibles. Le
facteur $h$ du produit scalaire ne change pas le minimiseur.

**Interprétation géométrique** (figure de la diapositive). $\Pi = JJ^+$ est le projecteur orthogonal sur le plan
tangent $\operatorname{Im} J$ à la variété $\mathcal M_\nu = \{D(z;\nu)\}$ : $\Pi^2 = \Pi$ et $\Pi^\top = \Pi$.
La vitesse du complet $f$ se décompose en $J\dot z = \Pi f$, la part que la variété peut suivre, et le résidu
$r = (I - \Pi) f$, orthogonal au plan tangent ($J^\top r = 0$, vérifié à $3\cdot10^{-16}$ par le test 3). C'est la
Galerkin sur variété de [Lee & Carlberg, 2020], et la projection de Galerkin classique quand la variété est un plan.

**Elle prolonge la Galerkin POD.** Si $N \equiv 0$ : $J = V$, $J^\top J = I$, $J^+ = V^\top$, donc
$\dot z = V^\top\big(A(\bar u + Vz) + b\big) = V^\top AV\,z + V^\top(A\bar u + b)$ : c'est
$\dot z = \hat A z + \hat c$ de la note linéaire [Benner, Gugercin & Willcox, 2015]. Le test 2 vérifie que le code
redonne exactement la Galerkin POD à matériau entier.

### 5.2 Pourquoi Galerkin, et pas LSPG ni une dynamique apprise

- **LSPG** (Lee & Carlberg) minimise le résidu des équations **discrétisées en temps** : on choisit d'abord un schéma
  (BDF, par exemple), puis on minimise son résidu à chaque pas. Il n'y a pas de champ de vitesse $g(z, \nu)$ en temps
  continu. Or la Liouville en demande un : $\partial_t p_q + \nabla_z\cdot(g(\cdot, \nu_q)\,p_q) = 0$. LSPG vise de
  plus les problèmes de transport, où Galerkin peut être instable.
- **Une dynamique latente apprise** ($\dot z = $ un réseau, ou des opérateurs inférés) serait non intrusive, mais
  n'aurait aucune des garanties du §6 (énergie décroissante, Céa, borne).

### 5.3 Mise en œuvre (phase en ligne)

- **Trajectoires.** Pour $Q$ matériaux, les $Q$ EDO latentes (2 inconnues chacune) sont empilées en une seule EDO
  à $2Q$ inconnues. Elle est résolue par `solve_ivp`, méthode BDF (implicite, car le champ est raide), avec
  rtol $10^{-10}$ et atol $10^{-12}$. La jacobienne est diagonale par blocs $2\times2$ : $\dot z_q$ ne dépend que de
  $z_q$. Chaque bloc est calculé par différentiation automatique (`jax.jacfwd`), et l'ensemble est passé en matrice
  creuse.
- **Équilibres.** Newton amorti sur $g(z, \nu) = 0$, en partant de $z(t = 1)$, jusqu'à $|g| \le 10^{-12}$. Le pas est
  divisé par 2 tant que $|g|$ ne décroît pas.
- **Coût d'une évaluation de $g$** :
  - décoder : le réseau, environ 12 000 multiplications ;
  - appliquer $A$ : tridiagonal, $O(N)$ ;
  - $J$ : 2 passes en mode direct ;
  - résoudre un système $2 \times 2$.

  Pour 256 matériaux : 4 à 7 s, avec 1600 à 2600 évaluations du champ empilé.
- **Intrusive.** Il faut $A(\nu)$ et $b(\nu)$, comme pour la Galerkin POD.

---

## 6. Pourquoi c'est cohérent (1) : flot de gradient et lemme de Céa (diapositive « Cohérence (1) »)

### 6.1 Le modèle complet est un flot de gradient

Avec $\Psi_\nu(u) = \tfrac12\langle u, -Au\rangle_h - \langle b, u\rangle_h$, la dérivée dans la direction $v$ est
$$
d\Psi_\nu(u)[v] = \langle -Au, v\rangle_h - \langle b, v\rangle_h = \langle -f_\nu(u), v\rangle_h ,
$$
car $A$ est symétrique. Donc $f_\nu = -\nabla_h\Psi_\nu$ : le gradient de $\Psi_\nu$ pour le produit
$\langle\cdot,\cdot\rangle_h$. L'équation de la chaleur fait descendre l'énergie $\Psi_\nu$.

En développant avec $-Au^* = b$ :
$$
\tfrac12\lVert u - u^*\rVert_E^2 = \tfrac12\langle u, -Au\rangle_h - \langle u, b\rangle_h + \tfrac12\langle u^*, b\rangle_h
\quad\Longrightarrow\quad \Psi_\nu(u) = \tfrac12\lVert u - u^*_\nu\rVert_E^2 - \tfrac12\langle u^*_\nu, b\rangle_h .
$$
L'énergie est, à une constante près, la distance à l'équilibre en norme d'énergie.

### 6.2 La Galerkin sur la variété est aussi un flot de gradient

Posons $\varphi(z) = \Psi_\nu(D(z;\nu))$. Son gradient euclidien en $z$ vaut
$\nabla_z\varphi = J^\top\nabla\Psi_\nu = -h\,J^\top f_\nu(D)$, le gradient euclidien de $\Psi_\nu$ étant $-h f$. Avec
$G = h\,J^\top J$ :
$$
-G^{-1}\nabla_z\varphi = (hJ^\top J)^{-1}\,h\,J^\top f = J^+ f = \dot z .
$$
La Galerkin est la descente de gradient de $\varphi$ pour la métrique $G$. $G$ est la **métrique induite** :
$G_{ij} = \langle\partial_{z_i}D, \partial_{z_j}D\rangle_h$ mesure les longueurs dans le plan latent comme les
longueurs correspondantes sur la variété. Le long d'une trajectoire :
$$
\frac{d}{dt}\varphi(z(t)) = \nabla_z\varphi\cdot\dot z = -h\,f^\top J J^+ f = -h\,\lVert\Pi f\rVert^2 = -\lVert J\dot z\rVert_h^2 \le 0 .
$$

**Conséquences.**
- **L'énergie décroît**, et elle est minorée. Les trajectoires latentes restent donc dans
  $\{\lVert D(z) - u^*\rVert_E \le \lVert D(z_0) - u^*\rVert_E\}$, donc bornées : $z = E(D(z))$ et $E$ est
  linéaire.
- **Elles tendent vers l'ensemble des points critiques de $\varphi$** (principe de LaSalle), puisque
  $\int_0^\infty\lVert J\dot z\rVert_h^2\,dt < \infty$.
- **Stabilité.** À un équilibre $z^*$, $\nabla\varphi(z^*) = 0$, donc la linéarisation est $\partial_z g(z^*) = -G^{-1}H$,
  où $H$ est la hessienne de $\varphi$ en $z^*$. $-G^{-1}H$ est semblable à la matrice symétrique $-G^{-1/2}HG^{-1/2}$ :
  ses valeurs propres sont réelles, et négatives si et seulement si $H \succ 0$. **Équilibres stables = minima
  locaux stricts.**
  - Mesuré aux 256 nœuds QMC : $\max\operatorname{Re}\lambda = -5{,}8$ (conductivité) et $-9{,}9 \approx -\pi^2$
    (source, où $k = 1$ : c'est le mode lent).
- **Une dynamique latente apprise ne garantit rien de tout cela.** Rien n'empêche un réseau $\dot z = \mathcal N(z, \nu)$
  d'avoir des cycles, des équilibres instables ou des trajectoires qui divergent hors des données.

### 6.3 L'équilibre : un lemme de Céa sur la variété

$g(z^*, \nu) = 0 \iff J^\top f_\nu(D(z^*)) = 0 \iff \nabla_z\varphi(z^*) = 0 \iff \nabla_z\,\tfrac12\lVert D(z;\nu) - u^*_\nu\rVert_E^2 = 0$
en $z^*$. L'équilibre de Galerkin est un **point critique de la distance en énergie à l'équilibre exact**.
- Si c'en est le minimum global, $D(z^*)$ est la **meilleure approximation de $u^*_\nu$ sur la variété** en norme
  d'énergie. C'est le lemme de Céa [Céa, 1964] avec la constante 1 du cas symétrique : en éléments finis, la solution
  de Galerkin d'un problème symétrique coercif est la projection orthogonale en énergie. Ici, la « projection » est
  sur une variété courbe.
- **Le vérifier** : si $z^*$ est le minimum global, il fait au moins aussi bien que n'importe quel autre point, en
  particulier que $E(u^*)$, la projection POD de $u^*$. On mesure donc le rapport
  $\lVert D(z^*) - u^*\rVert_E / \lVert D(E(u^*)) - u^*\rVert_E$. Il vaut au plus 1,0000 pour les 100 matériaux de test
  et les 6 décodeurs (§13). C'est une condition nécessaire, pas une preuve du minimum global ; mais aucun équilibre
  parasite n'apparaît.

### 6.4 Conséquence pour $T^*$ : pourquoi la norme d'énergie dans la perte

$T(u) = \langle 1, u\rangle_h$, donc avec le fait 3 (§0) :
$$
|T(D(z^*)) - T^*| = |\langle 1, D(z^*) - u^*\rangle_h| \le \lVert 1\rVert_{E^*}\,\lVert D(z^*) - u^*\rVert_E .
$$
$\lVert 1\rVert_{E^*}^2 = \langle 1, w\rangle_h$ avec $-Aw = 1$ : c'est $\int w$, où $w$ est l'équilibre pour une
source unité. Pour $k = 1$, $w = x(1-x)/2$, $\int w = 1/12$, donc $\lVert 1\rVert_{E^*} \approx 0{,}29$. L'erreur sur
$T^*$ est tenue par l'erreur de reconstruction **en norme d'énergie** de $u^*$. C'est pourquoi la perte mesure
l'équilibre dans cette norme (terme (c), §8).

---

## 7. Pourquoi c'est cohérent (2) : la borne a posteriori (diapositive « Cohérence (2) »)

### 7.1 L'équation de l'erreur

Avec $e(t) = u(t) - D(z(t))$, $u$ la solution exacte et $z(t)$ la trajectoire de Galerkin :
$$
\dot e = \dot u - J\dot z = (Au + b) - \Pi f(D) = (Au + b) - f(D) + (I - \Pi) f(D) = A(u - D) + r = Ae + r ,
$$
car $f(D) = AD + b$. L'erreur obéit à la même équation de la chaleur, forcée par le résidu $r$.

### 7.2 L'estimation d'énergie

$$
\tfrac12\frac{d}{dt}\lVert e\rVert_h^2 = \langle e, \dot e\rangle_h = \langle e, Ae\rangle_h + \langle e, r\rangle_h
= -\lVert e\rVert_E^2 + \langle e, r\rangle_h .
$$
Par le fait 3 (Cauchy-Schwarz) puis l'inégalité de Young $ab \le \tfrac12 a^2 + \tfrac12 b^2$ :
$$
\langle e, r\rangle_h \le \lVert e\rVert_E\,\lVert r\rVert_{E^*} \le \tfrac12\lVert e\rVert_E^2 + \tfrac12\lVert r\rVert_{E^*}^2
\quad\Longrightarrow\quad
\frac{d}{dt}\lVert e\rVert_h^2 + \lVert e\rVert_E^2 \le \lVert r\rVert_{E^*}^2 .
$$
On intègre de 0 à $t$ :
$$
\boxed{\ \lVert e(t)\rVert_h^2 + \int_0^t \lVert e\rVert_E^2\,ds \;\le\; \lVert e(0)\rVert_h^2 + \int_0^t \lVert r\rVert_{E^*}^2\,ds\ }
$$

### 7.3 Ce qu'elle apporte

- **Elle est calculable sans la solution complète.** Le membre de droite ne demande que $e(0) = u_0 - D(z_0)$ ($u_0$
  est connu) et $r(t)$. $r(t)$ se calcule à partir de $z(t)$, $A$ et $b$, et $(-A)^{-1}r$ est une résolution
  tridiagonale. C'est un **certificat par matériau** : on sait, sans résoudre le modèle complet, que l'erreur de ce
  matériau est au plus tant. Le membre de gauche (l'erreur vraie) ne sert qu'à vérifier la borne.
- **C'est l'estimation d'énergie qui sert de perte au PINN**, ici appliquée à un réduit sur variété. On est dans
  l'esprit des bornes a posteriori des bases réduites paraboliques [Grepl & Patera, 2005], qui bornent l'erreur par le
  résidu en norme duale.
- **Elle relie la qualité du réduit à l'hypothèse essentielle du support.** $r = 0$ sur les données, c'est dire que
  la vitesse du modèle complet est tangente à la variété. Dans ce cas, les variables latentes prédisent exactement
  leur propre évolution : bien reconstruire ne suffit pas, il faut aussi que la dynamique reste sur la variété. La
  borne quantifie l'écart à cette hypothèse.
- **Elle donne la perte** (§8) : on l'évalue sur la vraie solution projetée.

### 7.4 Quand est-elle exacte ?

Il y a égalité dans Cauchy-Schwarz si $(-A)^{1/2}e$ est proportionnel à $(-A)^{-1/2}r$, c'est-à-dire si
$e \propto (-A)^{-1}r$. Il y a égalité dans Young si $\lVert e\rVert_E = \lVert r\rVert_{E^*}$. Les deux ensemble
donnent $e = (-A)^{-1}r$, soit $Ae + r = 0$, soit $\dot e = 0$ : **l'erreur est quasi statique**, asservie au résidu.
C'est le cas de la POD (§13), où l'erreur est dans les modes rapides : ils relaxent en un temps $1/|\lambda| \ll 1$
vers leur valeur quasi statique.

**Efficacité.** On la définit à $t = 1$ par
$\eta = \big[(\lVert e(0)\rVert_h^2 + \int_0^1\lVert r\rVert_{E^*}^2)/(\lVert e(1)\rVert_h^2 + \int_0^1\lVert e\rVert_E^2)\big]^{1/2} \ge 1$.
Plus $\eta$ est proche de 1, plus la borne est fine.

---

## 8. Données et fonctionnelle de perte (diapositive « Données et fonctionnelle de perte »)

### 8.1 Données : des trajectoires exactes

$A(\nu)$ est symétrique, donc diagonalisable en base orthonormée : $A = Q\Lambda Q^\top$. La solution du système
linéaire est
$$
u(t) = u^* + e^{At}(u_0 - u^*) = u^* + Q\,e^{\Lambda t}\,Q^\top(u_0 - u^*) ,
$$
exacte à tout instant pour le modèle semi-discret. Il n'y a aucune erreur de schéma en temps : seuls restent les
arrondis du float64, et le test 1 la vérifie à $2\cdot10^{-13}$ contre `ChaleurJAX`.

**Instants $t_j = (j/100)^2$, $j = 0, \dots, 100$.** Les modes décroissent en $e^{\lambda t}$ avec $|\lambda|$ de 10
à $10^4$. Tout ce qui se passe vite se passe près de $t = 0$. Avec $t = s^2$ et $s$ uniforme, les instants sont serrés
au début ($dt = 2s\,ds$) : 11 instants dans $[0\,; 0{,}01]$, contre 2 pour une grille uniforme de même taille.

**Intégrale en temps : trapèzes en $s$.**
$\int_0^1 F(t)\,dt = \int_0^1 F(s^2)\,2s\,ds \approx \sum_j w_j F(t_j)$, avec $w_j = 2s_j/100$ (moitié aux bouts).
Le poids de $t = 0$ est nul ($s = 0$) : l'état initial est pris à part (terme (d)).

**Les jeux de matériaux**, tous disjoints :

| Jeu | Matériaux | Usage |
|---|---|---|
| apprentissage | les 400 premiers de `main.py` (graine 2026), ceux de la POD | 101 instants + l'équilibre = 102 clichés chacun, 40 800 en tout |
| suivi | 64 nouveaux tirages (graine 20 000) | choisir les paramètres retenus (perte exacte toutes les 100 itérations) |
| test | n° 400 à 499 de `main.py` | toutes les erreurs du §11 ; jamais vus pendant l'entraînement |
| Liouville | $2^8$ points de Sobol brouillés [Owen, 1997], envoyés sur la loi par sa fonction quantile | §14 |

**Pourquoi le modèle complet, pas le PINN, comme source de données.** La Galerkin exige $A(\nu)$ et $b(\nu)$ de toute
façon, et le modèle complet est exact et peu coûteux à $N = 50$ : 400 diagonalisations de $50\times50$.

### 8.2 La perte, terme par terme

$$
L(\theta) = E_\nu\Big[\int_0^1 \big(\underbrace{\lVert u - D_\theta(\hat z)\rVert_E^2}_{(a)} + \underbrace{\lVert(I - \Pi_\theta) f_\nu(D_\theta(\hat z))\rVert_{E^*}^2}_{(b)}\big)\,dt + \underbrace{\lVert u^* - D_\theta(E u^*)\rVert_E^2}_{(c)} + \underbrace{\lVert u_0 - D_\theta(z_0)\rVert_h^2}_{(d)}\Big], \quad \hat z = E(u).
$$

**(a) Erreur de projection, en norme d'énergie.** C'est le terme de données : le décodeur doit redonner $u$ à partir
de sa projection $\hat z = E(u)$. Pourquoi l'énergie plutôt que $L^2$ :
- **la Galerkin utilise $A\,D(z)$** : $f = AD + b$ contient la dérivée seconde. Une erreur de décodage $\delta$ qui
  oscille à l'échelle de la maille (par exemple $\delta_i = \varepsilon(-1)^i$) coûte $\varepsilon^2$ en $L^2$. Mais
  $A\delta$ est de taille $4k\varepsilon/h^2 \approx 10^4\varepsilon$ (fait 2), et cette vitesse parasite passe dans
  la dynamique latente. La norme d'énergie la paie $\approx 10^4\varepsilon^2$ ;
- **la Galerkin est optimale dans cette norme** (Céa, §6.3) : on entraîne dans la norme où la méthode en ligne
  travaille ;
- **elle tient l'erreur sur $T^*$** (§6.4).

**(b) Résidu, en norme duale.** C'est le $r$ de la borne (§7), mais évalué sur la **vraie solution projetée**
$\hat z(t) = E(u(t))$ plutôt que sur la trajectoire de Galerkin $z(t)$.
- **Il n'y a pas d'EDO dans la boucle d'entraînement.** Rétropropager à travers un solveur BDF serait coûteux et
  fragile. Ici, chaque cliché se traite indépendamment, en parallèle.
- **C'est cohérent** : si la fermeture tient, $z(t) \approx \hat z(t)$, et les deux résidus sont proches. On impose
  la cohérence en un pas, comme en apprentissage par « teacher forcing ».
- **Il est nul si et seulement si** la vitesse du complet est tangente à la variété aux points des données :
  l'hypothèse essentielle.
- **Avec $N \equiv 0$**, c'est le terme de fermeture de la Galerkin POD, $(I - VV^\top)f$. Il prolonge aux variétés
  l'idée d'ajouter les dérivées en temps aux clichés [Kunisch & Volkwein, 2001], et la cohérence sur $\dot z$ de
  [Champion et al., 2019] ; mais avec Galerkin au lieu d'une dynamique apprise.
- **Norme duale** : $r$ est une vitesse (une « force »). Son effet sur l'erreur passe par $(-A)^{-1}r$ (§7.4) : la
  norme duale mesure exactement cet effet.

**(c) Équilibre ($t = \infty$), en norme d'énergie.** L'intégrale en temps s'arrête à $t = 1$, mais $T^*$ est une
sortie du projet : son erreur est tenue par $\lVert D(E u^*) - u^*\rVert_E$ (§6.3, §6.4).

**(d) État initial, en norme $L^2$.** C'est le terme $\lVert e(0)\rVert_h^2$ de la borne. $u_0$ est le même pour tous
les matériaux, et $z_0 = E(u_0)$ aussi. Le terme force donc $D(z_0; \nu) \approx u_0$ pour **tout** $\nu$ :
$N(z_0, \nu)$ ne doit pas dépendre de $\nu$.

**Poids : tous à 1.** Chaque terme est dans les unités de la borne : $\int\lVert e\rVert_E^2$ à gauche,
$\lVert e(0)\rVert_h^2 + \int\lVert r\rVert_{E^*}^2$ à droite. Aucun poids n'est réglé à la main, comme pour le PINN.
L'espérance en $\nu$ est la moyenne sur les 400 matériaux.

### 8.3 Trois pertes : une ablation

| Perte | Termes | Ce qu'elle teste |
|---|---|---|
| `l2` | (a), (c), (d) en norme $L^2$, sans (b) | la perte usuelle d'un autoencodeur, celle de [Lee & Carlberg, 2020] |
| `energie` | (a), (c) en énergie, (d) en $L^2$, sans (b) | l'effet de la norme |
| `complete` | (a), (b), (c), (d) | l'effet du résidu |

L'ablation sépare l'effet de la **norme** de celui du **résidu**, sur l'erreur de la Galerkin elle-même (§11), pas
seulement sur la reconstruction.

---

## 9. Entraînement (diapositive « Entraînement »)

<p align="center"><img src="../presentation/figures/nl_apprentissage.png" width="70%"></p>

*Perte complète sur les 64 matériaux de suivi, divisée par celle de la POD (qui vaut 1 à l'itération 0), pour les
trois pertes. Pointillés verticaux : passage d'Adam à L-BFGS.*

### 9.1 Calculs dans la perte

- **float64** (`jax.config` activé par `chaleur.solveurs_jax`).
  - $A$ a des coefficients d'ordre $2k/h^2 \approx 5\,000$, et le résidu est une différence de quantités d'ordre
    $10^4\lVert u\rVert$.
  - En float32 (7 chiffres), il resterait une erreur relative d'ordre $10^{-3}$ sur le résidu, plus grande que les
    pertes qu'on veut atteindre.
- **$J$ par différentiation automatique en mode direct** (`jax.jacfwd`) : 2 directions latentes, donc le coût de
  2 passes du réseau.
- **Le gradient de la perte en $\theta$**, en mode inverse (`jax.value_and_grad`), traverse tout : le décodage, $J$,
  la résolution $2\times2$ de $\Pi f$ et les normes. Tout est compilé (`jax.jit`) et vectorisé sur les clichés et les
  matériaux (`jax.vmap`).
- **$(-A)^{-1}$ est précalculée pour chaque matériau d'apprentissage** (400 matrices $50\times50$, 8 Mo), pour la
  norme duale.

### 9.2 Lots sans biais

La perte exacte est une somme pondérée sur 400 matériaux × 102 clichés. Calculer le résidu en chaque point à chaque
itération serait trop lent ; on l'estime sur un lot, sans biais :
- **matériaux** : 32 tirés uniformément avec remise, facteur $400/32$ ;
- **instants** : pour chaque matériau, l'état initial et l'équilibre toujours, plus 62 instants tirés uniformément
  avec remise parmi les 100 instants $t_1, \dots, t_{100}$, facteur $100/62$.

Pourquoi c'est sans biais, pour un matériau : avec $J_1, \dots, J_{62}$ tirés uniformément parmi $\{1, \dots, 100\}$,
$$
E\Big[\tfrac{100}{62}\sum_{k=1}^{62} w_{J_k}\,\ell_{J_k}\Big] = \tfrac{100}{62}\cdot 62\cdot\tfrac1{100}\sum_{j=1}^{100} w_j\,\ell_j = \sum_j w_j\,\ell_j ,
$$
et de même pour les matériaux. Le test 2 compare la moyenne de 4000 lots à la perte exacte : écarts de 1,2 et
2,2 écarts-types. Un contrôle plus long, sur 200 000 lots, donne des rapports de 1,0003 et 0,9991.

### 9.3 Optimisation : Adam, puis L-BFGS

- **Adam** [Kingma & Ba, 2015] : gradient stochastique avec moments adaptatifs, robuste au bruit des lots.
  - 20 000 itérations, taux de $10^{-3}$ à $10^{-5}$ en décroissance exponentielle : $10^{-3}\cdot(10^{-2})^{k/20\,000}$ à
    l'itération $k$.
  - Sur 8 cœurs de PlaFRIM, suivi compris : environ 25 ms par itération avec la perte complète, 10 à 12 ms sans le
    résidu.
- **L-BFGS** [Liu & Nocedal, 1989] : quasi-Newton à mémoire limitée, avec recherche linéaire (`optax.lbfgs`).
  - 2000 itérations.
  - Il lui faut une fonction **déterministe** (paires de courbure, recherche linéaire) : on fixe un lot de 128 matériaux
    (sans remise) × 64 clichés, tiré une fois. C'est toujours un échantillon sans biais de la perte.
  - Environ 0,1 s par itération avec la perte complète, 0,04 s sans le résidu. Il apporte un dernier facteur 1,6 à 9
    (la marche à 20 000 sur la figure), plus en source.
  - C'est le schéma déjà utilisé pour le PINN.
- **Paramètres retenus** : toutes les 100 itérations, on calcule la perte **exacte** (sans tirage) sur les 64
  matériaux de suivi, et on garde les meilleurs paramètres. Dans les 6 cas, ce sont ceux de la **dernière** itération
  (22 000) : la perte baissait encore, **l'entraînement n'est pas convergé**. Plus d'itérations amélioreraient
  probablement les résultats.

### 9.4 Où et combien de temps

Sur **PlaFRIM** (cluster de formation), plutôt que sur la machine locale (8 cœurs). Les nœuds de calcul ont 24 cœurs
(partition `routage`) ; leurs GPU K40m sont trop anciens pour JAX, d'où le calcul sur processeur. Une tâche par cas
(`sbatch plafrim/variete.sbatch conductivite`, puis `source`) :
- les trois pertes s'entraînent en parallèle, chacune épinglée sur 8 cœurs (`taskset`) ;
- puis l'évaluation : matériaux de test, borne, Liouville.

| Perte | conductivité | source | perte complète de suivi / POD (conductivité, source) | résidu de suivi, de la POD à la fin (conductivité) |
|---|---|---|---|---|
| `l2` | 277 s | 268 s | 1,2e-2 ; 9,7e-4 | 2,2e-3 → 3,9e-5 |
| `energie` | 342 s | 328 s | 3,1e-3 ; 1,2e-4 | 2,2e-3 → 1,2e-5 |
| `complete` | 724 s | 692 s | **1,2e-3 ; 7,3e-5** | 2,2e-3 → 2,8e-6 |

Lecture :
- **La perte complète finale est 860 fois (conductivité) et 14 000 fois (source) plus petite que celle de la POD.**
- **Le résidu baisse avec les trois pertes.** Mieux reconstruire rend déjà la vitesse presque tangente. Mais il finit
  14 fois plus bas avec la perte complète qu'avec `l2` en conductivité, et 18 fois plus bas en source
  (de $3{,}8\cdot10^{-4}$ à $6{,}3\cdot10^{-7}$, $8{,}6\cdot10^{-8}$ et $3{,}6\cdot10^{-8}$).
- **Les trois entraînements d'un cas tournent en parallèle** : la phase d'entraînement dure autant que le plus long,
  celui de la perte complète (12 min). L'évaluation suit, dans la même tâche.

---

## 10. Validation : tests élémentaires (diapositive « Validation »)

But : vérifier que le code fait **exactement** ce que disent les formules, sur des cas dont la réponse est connue.
`validation/valid_variete.py` lance les six tests en un peu plus d'une minute (74 s en local). Les tests 1 à 4 se
passent de décodeur entraîné ; les tests 5 et 6 sont sautés tant que `main_variete.py` n'a pas tourné. Chaque test
s'arrête sur une assertion s'il sort de sa tolérance.

| Test | Ce qu'il vérifie | Pourquoi ce test | Écart mesuré (conductivité / source) |
|---|---|---|---|
| 1 | trajectoires exactes (diagonalisation) contre `ChaleurJAX` (exponentielle de Padé) | les données d'entraînement sont justes | 2e-13 / 1e-13 |
| 2 | $N \equiv 0$ : décodeur = POD ; champ, trajectoires (BDF) et équilibres (Newton) = Galerkin POD à matériau entier | la Galerkin sur variété prolonge la Galerkin POD (§5.1) : avec un réseau nul, on doit retomber sur le code existant | 0 ; 1e-14 ; 1e-10 (tolérance du BDF) ; 2e-14 |
| | les trois pertes JAX = un calcul numpy indépendant (`expm`, trapèzes, $\Pi = VV^\top$) | la perte calcule bien la formule du §8 | ≤ 3e-13 |
| | moyenne de 4000 lots / perte exacte | l'estimateur par lots est sans biais (§9.2) | 1,2 et 2,2 écarts-types |
| 3 | réseau à poids aléatoires : $E(D(z;\nu)) = z$ ; jacobienne contre différences finies | les identités du §3.2 valent pour **tout** $\theta$, pas seulement après entraînement | 1e-15 ; 1e-9 |
| | $\lambda_{\min}(J^\top J) \ge 1$ ; $J^\top(f - Jg) = 0$ ; $g$ = moindres carrés numpy | immersion et projection orthogonale (§3.2, §5.1) | 1,000000 ; 3e-16 ; 2e-14 |
| | $\Psi_\nu(D(z(t)))$ décroissante sur 401 instants ; tolérances de l'EDO $10^{-10}$ contre $10^{-12}$ | flot de gradient (§6.2) ; l'intégration en temps converge | aucune hausse ; 1e-10 |
| 4 | équilibres : $\lvert g(z^*)\rvert$ après Newton ; $\max\operatorname{Re}\lambda(\partial_z g)$ ; $z(t = 5)$ contre $z^*$ | Newton converge, les équilibres sont attractifs et ce sont bien les limites des trajectoires | 1e-13 ; −7,0 / −9,9 ; 6e-13 |
| | identité $\lVert D(z^*) - u^*\rVert_E = \lVert f(D(z^*))\rVert_{E^*}$ | à l'équilibre, $f(D) = A(D - u^*)$ : les deux normes de la perte sont cohérentes | 8e-13 |
| 5 | décodeurs entraînés, 100 matériaux de test, 2001 instants : borne vraie partout ; Céa | §7 et §6.3 sur les vrais décodeurs | oui pour les 6 ; rapport de Céa ≤ 1,0000 |
| 6 | perte de test de chaque décodeur / perte de la POD | l'entraînement généralise à des matériaux jamais vus | 2,9e-3 ; 1,6e-3 ; 2,3e-3 — 2,0e-4 ; 8,1e-5 ; 1,0e-4 |

Pourquoi l'identité du test 4 : à l'équilibre, $f(D) = AD + b = A(D - u^*)$ car $b = -Au^*$. Donc
$\lVert f(D)\rVert_{E^*}^2 = \langle A(D - u^*), (-A)^{-1}A(D - u^*)\rangle_h = \langle D - u^*, -A(D - u^*)\rangle_h = \lVert D - u^*\rVert_E^2$.

---

## 11. 100 matériaux de test : erreur de la Galerkin (diapositive « 100 matériaux de test »)

<p align="center"><img src="../presentation/figures/nl_erreur_t.png" width="85%"></p>

*Erreur relative $L^2$ de la Galerkin, moyenne sur les 100 matériaux de test, selon $t$.*

### 11.1 Les lignes et les colonnes

- **POD ($d_\nu = 2$) + Galerkin** : le réduit actuel (sous-espace actif).
- **POD ($\nu$ entier) + Galerkin** : même POD, matériau entier. C'est la **variété plate**, $N \equiv 0$ : elle
  sépare l'effet du matériau entier de celui du décodeur.
- **variété, perte `l2` / `energie` / `complete`** : les trois décodeurs entraînés, chacun avec sa Galerkin.
- **projection** $D(E(u))$ : la meilleure reconstruction de la vraie solution que permet le décodeur. **Galerkin** :
  la solution du réduit. Leur rapport mesure la **fermeture** : 1 si la dynamique latente ne perd rien.

| Conductivité | projection, trajectoires | Galerkin, trajectoires | Galerkin, équilibres | $\max_t \lvert\Delta T\rvert$ | $\lvert\Delta T^*\rvert$ | efficacité de la borne |
|---|---|---|---|---|---|---|
| POD ($d_\nu = 2$) + Galerkin | 2,0e-2 / 1,6e-1 | 2,2e-2 / 2,2e-1 | 2,3e-2 / 1,6e-1 | 2,2e-3 / 1,5e-2 | 5,8e-4 / 5,7e-3 | — |
| POD ($\nu$ entier) + Galerkin | 2,0e-2 / 1,6e-1 | 2,2e-2 / 2,4e-1 | 2,2e-2 / 1,7e-1 | 2,5e-3 / 1,9e-2 | 7,0e-4 / 7,9e-3 | 1,0 / 1,1 |
| variété, `l2` | 3,8e-4 / 2,4e-2 | 4,8e-4 / 2,7e-2 | 3,2e-4 / 6,6e-3 | 3,0e-4 / 4,6e-3 | 3,2e-6 / 2,9e-5 | 1,4 / 3,4 |
| variété, `energie` | 2,7e-4 / 2,0e-2 | 2,9e-4 / 2,2e-2 | 2,4e-4 / 7,8e-3 | 1,2e-4 / 1,4e-3 | 3,3e-6 / 3,7e-5 | 2,8 / 4,9 |
| **variété, `complete`** | 3,1e-4 / 1,9e-2 | **3,3e-4 / 2,0e-2** | 2,8e-4 / 1,3e-2 | **8,7e-5 / 1,2e-3** | **2,7e-6 / 3,3e-5** | 1,6 / 2,4 |

| Source | projection, trajectoires | Galerkin, trajectoires | Galerkin, équilibres | $\max_t \lvert\Delta T\rvert$ | $\lvert\Delta T^*\rvert$ | efficacité de la borne |
|---|---|---|---|---|---|---|
| POD ($d_\nu = 2$) + Galerkin | 1,2e-2 / 4,5e-2 | 1,2e-2 / 4,5e-2 | 1,5e-2 / 4,5e-2 | 7,9e-4 / 1,4e-3 | 3,9e-4 / 1,1e-3 | — |
| POD ($\nu$ entier) + Galerkin | 1,2e-2 / 4,5e-2 | 1,2e-2 / 4,5e-2 | 1,5e-2 / 4,5e-2 | 7,9e-4 / 1,4e-3 | 4,1e-4 / 1,2e-3 | 1,0 / 1,3 |
| variété, `l2` | 1,2e-4 / 6,0e-4 | 1,3e-4 / 6,2e-4 | 1,3e-4 / 6,0e-4 | 1,5e-5 / 5,3e-5 | 2,6e-6 / 1,6e-5 | 1,2 / 1,7 |
| variété, `energie` | 3,3e-5 / 2,6e-4 | 3,4e-5 / 2,6e-4 | 3,0e-5 / 1,5e-4 | 1,7e-5 / 6,9e-5 | 4,9e-7 / 2,7e-6 | 1,9 / 2,4 |
| **variété, `complete`** | 3,4e-5 / 2,4e-4 | **3,4e-5 / 2,4e-4** | 3,3e-5 / 1,3e-4 | **2,0e-5 / 5,7e-5** | **6,4e-7 / 3,3e-6** | 1,5 / 1,9 |

*Erreur relative $L^2$ par matériau et par instant (51 instants de 0 à 1), puis moyenne / max sur les 100 matériaux ;
$\Delta T$ : écart de $T = h\sum_i u_i$ par matériau ; efficacité de la borne à $t = 1$ (§7.4), moyenne / max.*

### 11.2 Ce qu'il faut en retenir

1. **La variété divise l'erreur moyenne de la Galerkin par 68 en conductivité et par 330 en source** (perte complète,
   contre le réduit actuel). Le maximum baisse d'un facteur 11 et 190, l'erreur sur $T(t)$ d'un facteur 25 et 40,
   celle sur $T^*$ d'un facteur 200 et 600.
2. **Le gain vient du décodeur, pas du matériau entier.** La variété plate fait comme le réduit actuel : à 2 modes, la
   limite est la POD, pas le sous-espace actif.
3. **La fermeture tient.** Galerkin / projection = 1,08 (conductivité) et 1,01 (source) avec la perte complète ; 1,25
   et 1,03 avec `l2`. Les variables latentes prédisent leur propre évolution : l'hypothèse essentielle est satisfaite.
   Le résidu dans la perte resserre la fermeture.
4. **La norme d'énergie fait l'essentiel pour les champs.** Passer de `l2` à `energie` divise l'erreur moyenne par
   1,6 et 3,8. **Le résidu sert à $T(t)$ et à la borne.** La perte complète divise $\max_t\lvert\Delta T\rvert$ par 1,4
   en conductivité, et l'efficacité de la borne passe de 2,8 à 1,6.
   - En source, `l2` reste le meilleur sur $T(t)$ ($1{,}5\cdot10^{-5}$) : $T$ est une moyenne de $u$, que la norme
     $L^2$ ajuste directement.
5. **Pourquoi la courbe `l2` est si basse à $t = 0$** sur la figure. Les trois pertes ont le même terme (d) pour
   l'état initial, en norme $L^2$, de poids 1. Mais dans les pertes en énergie, les autres termes sont mesurés en
   énergie, au moins $\pi^2 k$ fois plus grande que la norme $L^2$ (fait 2) : le terme (d) y pèse relativement peu,
   et l'optimisation le soigne moins.

---

## 12. Plan latent et matériau le plus difficile (diapositive « Plan latent et matériau le plus difficile »)

<p align="center"><img src="../presentation/figures/nl_pire.png" width="85%"></p>

*À gauche : plan latent (conductivité), 6 matériaux de test (n° 400 à 404 et n° 429, en trait épais). En gris épais,
$E(u(t))$ exacte ; en bleu, la Galerkin POD ($d_\nu = 2$) ; en vert, la Galerkin sur la variété. À droite : profils
du n° 429 à $t = 0{,}1$ et à l'équilibre.*

**Le plan latent.** Toutes les trajectoires partent du même $z_0$ (propriété 1, §3.2) et vont vers l'équilibre de
leur matériau. Ce plan est celui de la POD : un nuage de la Liouville y garde la même signification, que le réduit soit
la POD ou la variété. Les deux cas, avec 6 matériaux chacun :

<p align="center"><img src="../presentation/figures/nl_plan_latent.png" width="85%"></p>

**Le matériau n° 429**, $k = (2{,}43\,; 0{,}53\,; 1{,}84)$. Sa zone centrale est 3,5 à 4,6 fois moins conductrice que les
zones extérieures : la chaleur produite au centre ($f = 1$) s'évacue mal. Le profil a un **pic pointu au centre et des
coudes aux interfaces**.
- Ce matériau est dans la queue de la loi : $\log k_2 = -0{,}64 \approx -2{,}1\,\sigma$, et le contraste entre zones
  est fort.
- **POD** : 2 modes lisses, moyens sur tous les matériaux, ne peuvent pas représenter ce profil. Sa projection fait
  déjà 16 %, sa Galerkin 22 %. Sur la figure de droite, la courbe bleue rate le pic.
- **Variété** : 2,0 %. Sa projection fait 1,9 % : l'écart restant est une **limite de représentation** (le décodeur
  a vu peu de matériaux aussi contrastés), **pas de fermeture**.
- Le matériau suivant est à 0,62 %, puis deux à 0,26 %.
- Détail visible : à $t = 0$, la variété fait 0,94 % sur ce matériau contre 0,51 % pour la POD. Le terme (d) n'impose
  $D(z_0;\nu) \approx u_0$ que sur les matériaux d'apprentissage, et celui-ci est loin d'eux.

**Remède envisagé** : plus de matériaux d'apprentissage dans les queues (option `--n-app`) et un entraînement plus
long (§15).

---

## 13. Borne a posteriori et lemme de Céa sur le test (diapositive « Borne a posteriori et lemme de Céa »)

<p align="center"><img src="../presentation/figures/nl_borne.png" width="60%"></p>

*Chaque point est un matériau de test : en abscisse l'erreur vraie
$(\lVert e(1)\rVert_h^2 + \int_0^1\lVert e\rVert_E^2)^{1/2}$, en ordonnée la borne
$(\lVert e(0)\rVert_h^2 + \int_0^1\lVert r\rVert_{E^*}^2)^{1/2}$. Au-dessus de la diagonale, la borne est vraie.*

- **La borne est vraie partout** : pour chaque matériau de test, à chacun des 2001 instants (intégrales par les
  trapèzes sur $t = s^2$), et pour les 6 décodeurs.
- **Elle est fine.** Efficacité moyenne de 1,2 à 2,8 selon la perte, 4,9 au pire ; avec la perte complète, 1,6 en
  conductivité et 1,5 en source. La perte complète contient le résidu : en le réduisant, elle réduit le membre de
  droite, d'où une borne plus serrée qu'avec `energie` (2,8).
- **Pour la POD, elle est presque exacte** : efficacité moyenne 1,0, au pire 1,1 (conductivité) et 1,3 (source). Son
  erreur est dans les modes rapides (3 à 50), qui relaxent vite vers leur valeur quasi statique
  $e \approx (-A)^{-1}r$ : c'est le cas d'égalité du §7.4. Les points bleus sont sur la diagonale.
- **Céa** : pour les 100 matériaux de test, $\lVert D(z^*) - u^*\rVert_E \le \lVert D(E u^*) - u^*\rVert_E$ (rapport
  maximal 0,9999997). L'équilibre de Galerkin est au moins aussi bon que la projection de l'équilibre exact, comme le
  prévoit le §6.3.
- **Tous les équilibres sont attractifs** aux nœuds de la Liouville : $\max\operatorname{Re}\lambda = -5{,}8$ et
  $-9{,}9$.

---

## 14. Liouville réduite contre la référence (diapositive « Liouville réduite contre la référence »)

<p align="center"><img src="../presentation/figures/nl_liouville.png" width="75%"></p>

*Écart de $E[T(t)]$ à la référence. La bande grise est l'intervalle de confiance à 95 % de la référence : une courbe
dans la bande est indiscernable de la référence.*

### 14.1 Comment la Liouville est calculée ici

- **Caractéristiques.** L'état initial est fixé : pour chaque matériau, la densité latente est une masse de Dirac
  transportée le long de $z(t; \nu)$. La loi de $T(t)$ est l'image de la loi de $\nu$ par
  $\nu \mapsto T(D(z(t;\nu);\nu))$. Avec les $Q$ nœuds QMC $\nu_q$ (poids $1/Q$), on obtient
  $E[T(t)] \approx \frac1Q\sum_q T(D(z(t;\nu_q);\nu_q))$, et de même la loi complète (quantiles,
  $W_1$). C'est le transport exact du support (p. 3) ; il demande seulement de résoudre les $Q$ EDO latentes.
- **Pourquoi pas les volumes finis dans le plan $(z_1, z_2)$.** Ils transportent une densité sur une grille
  latente, puis décodent les cellules. Or le décodeur dépend de $\nu$ : il faudrait décoder chaque nuage avec son
  matériau. `Statistiques.depuis_volumes_finis` agrège les masses de tous les matériaux avant de décoder, ce qui ne
  convient pas ici. C'est noté en suite (§15). Avec un état initial fixé, les caractéristiques sont de toute façon
  exactes et bien moins chères.
- **Référence** : Monte Carlo à $2^{20}$ tirages du modèle complet (`main_reference.py`). Son intervalle de confiance
  à 95 % sur $E[T(t)]$ est d'environ $10^{-4}$ (conductivité) et $3\cdot10^{-5}$ (source).
- **Plancher de quadrature** : le modèle complet aux mêmes 256 nœuds. Son écart à la référence n'a aucune erreur de
  modèle : c'est l'erreur d'intégration de la quadrature QMC.
- **Écarts appariés** : on compare chaque réduit au modèle complet **aux mêmes nœuds**. L'erreur de quadrature,
  commune aux deux, s'annule : il reste l'erreur du réduit seul. C'est la bonne mesure quand le réduit est meilleur que
  le plancher.
- **$W_1/\sigma$** : distance de Wasserstein-1 entre la loi de $T(t)$ du réduit et celle de la référence
  [Villani, 2009], divisée par l'écart-type de $T(t)$. C'est une mesure sans dimension de l'écart **entre les lois**,
  pas seulement entre les moyennes.

### 14.2 Résultats ($Q = 2^8$, caractéristiques)

| | conductivité : contre la référence | conductivité : écart au complet | source : contre la référence | source : écart au complet |
|---|---|---|---|---|
| modèle complet (plancher) | 6,6e-5 | — | 1,7e-5 | — |
| POD ($d_\nu = 2$) + Galerkin | 1,2e-3 | 1,3e-3 | 7,4e-4 | 7,4e-4 |
| PINN | 1,2e-4 | 1,5e-4 | 6,5e-5 | 6,1e-5 |
| **variété (perte complète) + Galerkin** | **5,6e-5** | **2,5e-5** | **2,0e-5** | **2,0e-5** |

*$\max_t\lvert\Delta E[T(t)]\rvert$. Les autres lignes et colonnes ($W_1/\sigma$, $T^*$, pertes `l2` et `energie`)
sont dans la note, §8.3.*

1. **La variété atteint le plancher de quadrature dans les deux cas.** Contre la référence, elle fait comme le modèle
   complet aux mêmes nœuds : $5{,}6\cdot10^{-5}$ contre $6{,}6\cdot10^{-5}$, et $2{,}0\cdot10^{-5}$ contre
   $1{,}7\cdot10^{-5}$. Sur la figure, la courbe verte recouvre la noire : à $Q = 2^8$, l'erreur du réduit ne se voit
   plus.
2. **Les écarts appariés la mesurent quand même** : 50 et 37 fois plus petits que ceux de la POD sur $E[T(t)]$, et
   18 et 90 fois sur $W_1/\sigma$.
3. **Elle fait mieux que le PINN**, jusqu'ici le meilleur réduit : 6 et 3 fois plus près du complet sur $E[T(t)]$, 7
   et 30 fois sur $W_1/\sigma$. Et elle garde ce que le PINN n'a pas : un plan latent, la Galerkin, la borne.
4. **Coût** : 4 à 7 s pour les 256 matériaux, contre 0,01 s pour la POD (exponentielle exacte), 0,8 s pour le PINN et
   0,7 s pour le modèle complet. À $N = 50$, le réduit **n'est pas plus rapide** que le modèle complet (§16,
   « Le réduit est plus lent que le modèle complet ? »).

---

## 15. Bilan et suite (diapositive « Bilan et suite »)

**Bilan.**
- À $d_u = 2$, le bon encodeur-décodeur non linéaire n'est **pas une U-Net** mais une **correction de la POD
  conditionnée par le matériau**. Il manquait une dimension, pas de la courbure, et $\nu$ est connu pour chaque nuage
  de la Liouville.
- La **Galerkin sur la variété est cohérente** :
  - elle prolonge la Galerkin POD et garde la structure de flot de gradient (énergie décroissante, équilibres stables) ;
  - son équilibre vérifie un lemme de Céa ;
  - elle admet une borne a posteriori vraie et fine (efficacité ≤ 5).
- **Résultats** :
  - erreurs divisées par 68 et 330 ;
  - fermeture vérifiée ;
  - la Liouville atteint le plancher de quadrature et fait mieux que le PINN.

**Limites.**
1. **Intrusive** ($A$, $b$), comme la Galerkin POD. Et plus lente que le modèle complet à $N = 50$.
2. **Entraînement non convergé** (dernière itération retenue dans les 6 cas).
3. **Le matériau n° 429** (2 % en conductivité), dans la queue de la loi : une limite de représentation.
4. **Pas de volumes finis** dans le plan latent (§14.1).

**Suite.**
1. Volumes finis par matériau : décoder chaque nuage $p_q$ avec son $\nu_q$, pour comparer au transport sur grille.
2. Entraîner plus longtemps, avec plus de matériaux dans les queues (`--n-app`), et suivre le n° 429.
3. Version non intrusive : le même décodeur, entraîné sur les solutions du PINN, avec une dynamique latente apprise
   (comme `InferenceOperateurs`). On perdrait les garanties du §6, il faudrait donc les vérifier.

---

## 16. Questions probables et réponses

**« Pourquoi ne pas avoir réduit aussi le matériau ($d_\nu = 2$) ? »**
Le décodeur prend $\nu$ entier : trois entrées de plus, c'est gratuit. Réduire $\nu$ créait un plateau à l'étape
linéaire. Dans la Liouville, $\nu_q$ est une étiquette fixe de chaque nuage, pas une variable transportée : le
transport reste en dimension 2. Le cadre du support (loi jointe de $(z_u, \eta)$, $\eta$ fixe en temps) est respecté
avec $\eta = \nu$.

**« Est-ce encore une réduction, avec un décodeur à 48 sorties et 11 824 paramètres ? »**
Oui : l'état réduit a 2 composantes par matériau, et la Liouville transporte une densité dans un plan. Le décodeur est
une application fixe. En revanche, une évaluation du champ latent n'est pas réduite : il faut décoder puis appliquer
$A$, en $O(N)$ plus le réseau. La Galerkin POD, elle, précalcule $V^\top A V$ par la décomposition affine en $\nu$ et
ne coûte que $O(d_u^2)$ en ligne. La réduction porte ici sur la dimension de l'espace où l'on transporte la loi.

**« Le réduit est plus lent que le modèle complet ? »**
À $N = 50$, oui : 4 à 7 s contre 0,7 s pour 256 matériaux. Le modèle complet est minuscule. L'intérêt de la réduction,
dans ce projet, est de rendre la Liouville bidimensionnelle (transport dans le plan latent), pas d'accélérer l'EDO.
Pour un grand $N$, il faudrait en plus une hyper-réduction (évaluer $A\,D$ sur peu de points) et la pré-réduction
POD (§4).

**« Que se passe-t-il pour un matériau très différent des données ? »**
Rien ne casse :
- tanh est bornée ;
- $J^\top J \succeq I$ partout, donc la Galerkin est définie ;
- le flot de gradient garantit énergie décroissante et trajectoires bornées.

L'erreur grandit (n° 429 : 2 %), mais la borne a posteriori la certifie sans calcul complet.

**« Pourquoi Galerkin plutôt qu'une dynamique latente apprise, comme pour les opérateurs inférés ? »**
Pour les garanties : flot de gradient, Céa, borne a posteriori. Une dynamique apprise n'en a aucune, et il faudrait
l'entraîner en plus. Le prix est l'intrusivité.

**« Pourquoi pas LSPG ? »**
LSPG n'a pas de champ de vitesse en temps continu, et la Liouville en demande un (§5.2).

**« Pourquoi mettre le résidu dans la perte, s'il baisse déjà avec les autres pertes ? »**
Il finit 14 à 18 fois plus bas, ce qui améliore $T(t)$ en conductivité et resserre la borne (efficacité 1,6 au lieu
de 2,8). Le prix : un entraînement deux fois plus long (12 min au lieu de 5,5).

**« Comment savez-vous que l'équilibre est unique ? »**
On ne le sait pas en général : $\Psi_\nu\circ D$ n'est pas convexe. On vérifie deux choses, et aucun équilibre
parasite n'apparaît :
- le rapport de Céa est ≤ 1 pour les 100 matériaux de test : l'équilibre fait au moins aussi bien que la projection
  de $u^*$ ;
- tous les équilibres sont attractifs (valeurs propres réelles négatives).

Newton part de $z(1)$, déjà proche de l'équilibre.

**« Pourquoi l'espérance conditionnelle par plus proches voisins ? »**
C'est une estimation non paramétrique de $E[q \mid z]$, la meilleure correction possible qui ne dépende que de $z$.
Si elle n'aide pas, aucun réseau dont l'entrée est $z$ seul ne peut aider. C'est un argument plus fort qu'un essai
d'architecture de plus.

**« Pourquoi tanh, et pas une autre activation lisse ? »**
Il faut une activation au moins $C^2$ (Newton, jacobienne du BDF) : cela exclut ReLU. D'autres activations lisses
(softplus, GELU) conviendraient sans doute ; tanh est en plus bornée, et c'est le choix du PINN.

**« Pourquoi la variété plate fait-elle un peu moins bien que la POD $d_\nu = 2$ sur $E[T(t)]$ en conductivité
($1{,}8\cdot10^{-3}$ contre $1{,}2\cdot10^{-3}$) ? »**
Les deux font la même erreur de champ (2,2 %). L'écart sur $E[T(t)]$ n'a pas été étudié. Une compensation d'erreurs
entre la troncature POD et la réduction du matériau est plausible, mais ce n'est pas démontré.

**« L'entraînement est-il reproductible ? »**
Les graines sont fixées (initialisation, lots, suivi). Les décodeurs entraînés sont versionnés
(`resultats/variete_*.pkl`, avec la configuration, l'historique et la version de JAX). Un réentraînement sur une autre
machine peut différer légèrement : les sommes en parallèle ne s'additionnent pas dans le même ordre.

**« Le tableau des mesures préliminaires est-il reproductible ? »**
Pas par une commande du dépôt : il vient de scripts d'essai (§2.1). Les chiffres du décodeur retenu, eux, le sont
(§17).

---

## 17. Reproduire

```bash
JAX_PLATFORMS=cpu .venv/bin/python validation/valid_variete.py                 # tests 1 à 4 ; 5 et 6 si les .pkl existent
JAX_PLATFORMS=cpu .venv/bin/python main_variete.py --cas conductivite --rapide # essai de bout en bout (≈ 40 s)
sbatch plafrim/variete.sbatch conductivite                                       # PlaFRIM : 3 pertes en parallèle, puis évaluation
JAX_PLATFORMS=cpu .venv/bin/python main_variete.py --cas conductivite          # en local : charge les .pkl et évalue
JAX_PLATFORMS=cpu .venv/bin/python presentation/figures_variete.py             # figures nl_* de la présentation et de ce document
cd presentation && pdflatex reduction_non_lineaire.tex && pdflatex reduction_non_lineaire.tex
```

Prérequis : `main.py` (Monte Carlo et POD), `main_reference.py` (référence à $2^{20}$ tirages), et `main_pinn.py`
pour la ligne PINN (facultative).

| Fichier | Rôle |
|---|---|
| [`reduction/variete.py`](../reduction/variete.py) | trajectoires exactes, `VarieteConditionnee`, `Donnees`, `Lots`, perte, `entrainer`, `GalerkinVariete` |
| [`main_variete.py`](../main_variete.py) | entraînement ou chargement, erreurs de test, borne, Céa, Liouville, figure de synthèse |
| [`validation/valid_variete.py`](../validation/valid_variete.py) | tests élémentaires (§10) |
| [`plafrim/variete.sbatch`](../plafrim/variete.sbatch) | tâche Slurm d'un cas |
| [`presentation/figures_variete.py`](../presentation/figures_variete.py) | figures `nl_*` |
| [`presentation/reduction_non_lineaire.tex`](../presentation/reduction_non_lineaire.tex) | la présentation |

## Références

Chacune est citée à l'endroit où elle sert, ci-dessus.

- A. Iollo, *Réduction d'incertitude par l'équation de Liouville*, support de cours.
- D. Amsallem, C. Farhat, Interpolation method for adapting reduced-order models and application to aeroelasticity,
  *AIAA J.* 46(7):1803–1813, 2008. <https://doi.org/10.2514/1.35374>
- J. Barnett, C. Farhat, Y. Maday, Neural-network-augmented projection-based model order reduction for mitigating the
  Kolmogorov barrier to reducibility, *J. Comput. Phys.* 492:112420, 2023. <https://arxiv.org/abs/2212.08939>
- P. Benner, S. Gugercin, K. Willcox, A survey of projection-based model reduction methods for parametric dynamical
  systems, *SIAM Review* 57(4):483–531, 2015. <https://doi.org/10.1137/130932715>
- J. Céa, Approximation variationnelle des problèmes aux limites, *Ann. Inst. Fourier* 14(2):345–444, 1964.
  <https://doi.org/10.5802/aif.181>
- K. Champion, B. Lusch, J. N. Kutz, S. L. Brunton, Data-driven discovery of coordinates and governing equations,
  *PNAS* 116(45):22445–22451, 2019. <https://doi.org/10.1073/pnas.1906995116>
- F. Falck et al., A multi-resolution framework for U-Nets with applications to hierarchical VAEs, *NeurIPS*, 2022.
  <https://arxiv.org/abs/2301.08187>
- S. Fresca, A. Manzoni, POD-DL-ROM: enhancing deep learning-based reduced order models for nonlinear parametrized
  PDEs by proper orthogonal decomposition, *Comput. Methods Appl. Mech. Engrg.* 388:114181, 2022.
  <https://arxiv.org/abs/2101.11845>
- X. Glorot, Y. Bengio, Understanding the difficulty of training deep feedforward neural networks, *AISTATS*, 2010.
- M. A. Grepl, A. T. Patera, A posteriori error bounds for reduced-basis approximations of parametrized parabolic
  partial differential equations, *ESAIM: M2AN* 39(1):157–181, 2005. <https://doi.org/10.1051/m2an:2005006>
- D. P. Kingma, J. Ba, Adam: a method for stochastic optimization, *ICLR*, 2015. <https://arxiv.org/abs/1412.6980>
- K. Kunisch, S. Volkwein, Galerkin proper orthogonal decomposition methods for parabolic problems, *Numer. Math.*
  90(1):117–148, 2001. <https://doi.org/10.1007/s002110100282>
- K. Lee, K. Carlberg, Model reduction of dynamical systems on nonlinear manifolds using deep convolutional
  autoencoders, *J. Comput. Phys.* 404:108973, 2020. <https://arxiv.org/abs/1812.08373>
- D. C. Liu, J. Nocedal, On the limited memory BFGS method for large scale optimization, *Math. Program.* 45:503–528,
  1989. <https://doi.org/10.1007/BF01589116>
- M. Marion, R. Temam, Nonlinear Galerkin methods, *SIAM J. Numer. Anal.* 26(5):1139–1157, 1989.
  <https://doi.org/10.1137/0726063>
- A. B. Owen, Scrambled net variance for integrals of smooth functions, *Ann. Statist.* 25(4):1541–1562, 1997.
- O. Ronneberger, P. Fischer, T. Brox, U-Net: convolutional networks for biomedical image segmentation, *MICCAI*, 2015.
  <https://arxiv.org/abs/1505.04597>
- C. Villani, *Optimal Transport: Old and New*, Springer, 2009.
