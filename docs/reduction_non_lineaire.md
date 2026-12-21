# Encodeur-décodeur non linéaire et Galerkin sur la variété

*Partie 2, étape 2 du projet : équation de la chaleur 1D à conductivité **ou** source aléatoire.*

Cette note explique quel encodeur-décodeur non linéaire on a choisi et pourquoi, comment on l'entraîne (données,
perte), pourquoi la projection de Galerkin dans l'espace latent est cohérente, et ce que cela donne contre la POD et
le PINN. Le code est dans [`reduction/variete.py`](../reduction/variete.py), [`main_variete.py`](../main_variete.py)
et [`validation/valid_variete.py`](../validation/valid_variete.py). La présentation associée est
[`presentation/reduction_non_lineaire.pdf`](../presentation/reduction_non_lineaire.pdf) ; chaque diapositive est
expliquée en détail, calculs compris, dans [`reduction_non_lineaire_explications.md`](reduction_non_lineaire_explications.md).

---

## 1. Point de départ

Le réduit linéaire (note [`reduction_lineaire.md`](reduction_lineaire.md)) enchaîne une POD à $d_u = 2$ modes, un
sous-espace actif à $d_\nu = 2$ directions pour le matériau, et la projection de Galerkin. Sur les 100 matériaux de
test, son erreur relative est de 2,2 % en moyenne et 22 % au pire en conductivité, 1,2 % et 4,5 % en source (même
note, §7.1). Dans la Liouville réduite, elle domine l'erreur : $\max_t |\Delta E[T(t)]| = 1{,}2\cdot10^{-3}$ en
conductivité, contre $6{,}6\cdot10^{-5}$ pour le plancher de quadrature (modèle complet aux mêmes nœuds) et
$1{,}2\cdot10^{-4}$ pour le PINN ([`README`](../README.md), section Liouville réduite).

La suite prévue (même note, §8) était un encodeur-décodeur non linéaire à $d_u = 2$, puis Galerkin dans l'espace
latent. La question : quel encodeur-décodeur, entraîné sur quoi, avec quelle perte, et la Galerkin a-t-elle un sens ?

## 2. Ce que disent les mesures : il manque une dimension, pas de la courbure

Avant de choisir, on a mesuré l'erreur de **reconstruction** $D(E(u))$ de plusieurs candidats à $d_u = 2$ (environ
30 s d'entraînement chacun ; essais préliminaires, hors des scripts du dépôt). Données : trajectoires exactes des
400 matériaux d'apprentissage aux instants $t = s^2$ (101 instants) et leurs équilibres ; erreur sur les 100
matériaux de test.

| Reconstruction à $d_u = 2$ | conductivité, trajectoires | conductivité, équilibres | source, trajectoires | source, équilibres |
|---|---|---|---|---|
| POD à 2 modes (référence) | 1,8e-2 / 1,6e-1 | 2,0e-2 / 1,4e-1 | 8,7e-3 / 4,5e-2 | 1,5e-2 / 4,5e-2 |
| autoencodeur entièrement non linéaire (perceptron 50-64-64-**2**-64-64-50) | 1,8e-2 / 1,6e-1 | 2,0e-2 / 1,4e-1 | 9,2e-3 / 4,6e-2 | 1,6e-2 / 4,6e-2 |
| meilleure correction possible dans le plan POD, $E[q \mid z]$ (plus proches voisins) | 1,6e-2 / 1,8e-1 | 1,6e-2 / 1,0e-1 | 8,6e-3 / 7,0e-2 | 1,4e-2 / 4,7e-2 |
| POD à 3 modes (pour mémoire) | 4,6e-3 / 2,2e-2 | 6,2e-3 / 2,2e-2 | 1,1e-3 / 6,4e-3 | 1,8e-3 / 6,4e-3 |
| base POD propre à chaque matériau, 2 modes (borne idéale) | 2,1e-3 / 1,3e-2 | | 3,0e-4 / 1,1e-3 | |
| **correction conditionnée $\bar u + Vz + \bar V N(z, \nu)$** (perte $L^2$) | **6,3e-4** / 3,5e-2 | **7,8e-4** / 2,7e-2 | **1,1e-4** / 5,6e-4 | **1,4e-4** / 5,6e-4 |

*Erreur relative $L^2$ moyenne / maximale par matériau et par instant.*

**Lecture.**
1. **Un autoencodeur non linéaire ne fait pas mieux que la POD à $d_u = 2$.** Il retombe exactement sur son erreur.
   L'état $u(t; \nu)$ dépend de quatre paramètres $(t, \nu_1, \nu_2, \nu_3)$ : deux coordonnées latentes ne peuvent
   pas les porter tous, qu'on les décode linéairement ou non. La troisième coordonnée POD n'est pas non plus une
   fonction des deux premières : la meilleure correction dans le plan POD, $E[q \mid z]$, ne gagne presque rien.
   Ce n'est pas une barrière de Kolmogorov (il n'y en a pas ici, note linéaire §3.3) : il manque une dimension, pas
   de la courbure.
2. **Le matériau est connu : il suffit de le donner au décodeur.** Dans la Liouville réduite, chaque nuage correspond à
   un nœud $\nu_q$ connu. $z$ n'a alors plus à porter que l'évolution à matériau fixé, et l'erreur moyenne baisse d'un
   facteur 25 à 30 en conductivité, 80 à 100 en source.
3. **Une exception reste.** Le pire cas en conductivité vient d'un seul matériau de test, $k = (2{,}43\,; 0{,}53\,;
   1{,}84)$, dans la queue de la loi : c'est aussi lui qui fait les 22 % de la POD. Le matériau suivant est à
   $4{,}3\cdot10^{-3}$.

## 3. L'encodeur-décodeur retenu

$$
z = E(u) = V^\top(u - \bar u), \qquad
D(z; \nu) = \bar u + V z + \bar V\, N_\theta\big(z, p(\nu)\big).
$$

- $\bar u$, $V$ : la POD du réduit linéaire (mêmes 400 matériaux, mêmes modes) ; $\bar V$ : les 48 autres modes POD,
  tout le complément orthogonal.
- $p(\nu) = (\varphi(\nu) - E\varphi)/\sigma_\varphi$ : la variable normalisée du matériau ($\varphi = \log k$ ou $s$),
  comme pour le PINN.
- $N_\theta$ : perceptron 5 → 64 → 64 → 64 → 48, activation tanh, poids de Glorot [Glorot & Bengio, 2010]. Ses
  sorties sont multipliées par l'écart-type de chaque coefficient $q_j = \bar V_j^\top(u - \bar u)$ des données.

Cinq propriétés tiennent par construction :
1. **$E(D(z; \nu)) = z$ pour tout $\nu$**, car $V^\top\bar V = 0$. Le plan latent et l'état initial
   $z_0 = E(u_0)$ sont ceux de la POD, communs à tous les matériaux : nuages et figures se comparent directement.
2. **Le décodeur est une immersion partout.** Sa jacobienne $J = \partial_z D = V + \bar V\,\partial_z N$ vérifie
   $J^\top J = I + \partial_z N^\top \partial_z N \succeq I$ : la Galerkin (§4) n'est jamais singulière, même hors des
   données.
3. **Le modèle contient la POD.** $N \equiv 0$ redonne la POD exactement. La dernière couche est initialisée à zéro :
   l'entraînement part de la POD.
4. **tanh est $C^\infty$ et bornée.** La Galerkin demande une jacobienne lipschitzienne, Newton ses dérivées : ReLU
   est exclue.
5. **Le matériau n'est pas réduit** ($d_\nu = M = 3$), comme pour le PINN : plus de plateau dû au sous-espace actif.
   Décoder à partir de la paire $(z, \nu)$ est cohérent avec le support : la loi transportée est celle de $(z_u, \eta)$,
   avec $\eta$ fixe en temps (support, p. 2).

**Pourquoi pas une U-Net** [Ronneberger et al., 2015]. Ses connexions de saut portent les traits de $u$ de
l'encodeur au décodeur et contournent le goulot [Falck et al., 2022]. Or pendant la Galerkin on ne dispose que de $z$
(note linéaire, §3.5).

**Pourquoi pas un autoencodeur convolutif** [Lee & Carlberg, 2020]. Il est fait pour les grands maillages et le
transport (invariance par translation, barrière de Kolmogorov). Ici $N = 50$, les interfaces sont fixes, et il n'y a
ni invariance ni barrière. Surtout, sans le matériau, il ne bat pas la POD à $d_u = 2$ (§2).

**Ce qu'on garde de l'idée de l'U-Net** : le décodeur prédit les fines échelles (modes POD 3 à 50, rangés par
énergie) à partir des grosses ($z$) et du matériau. C'est l'idée « petites échelles asservies aux grandes » de la
Galerkin non linéaire [Marion & Temam, 1989]. C'est aussi celle de PROM-ANN [Barnett, Farhat & Maday, 2023], qui
corrige la POD par un réseau sur le complément orthogonal, mais sans conditionnement. Pour un grand maillage, on
garderait la pré-réduction POD avant le réseau [Fresca & Manzoni, 2022].

**Pourquoi pas une base qui dépend du matériau**, $D = \bar u(\nu) + V(\nu) z$ [Amsallem & Farhat, 2008]. Sa borne
idéale (§2, base propre à chaque matériau) est environ 3 fois moins bonne que la correction conditionnée, et chaque
matériau aurait son propre plan latent.

## 4. La Galerkin dans l'espace latent est cohérente

Pour $\nu$ fixé, avec $f_\nu(u) = A(\nu) u + b(\nu)$ :

$$
\dot z = g(z, \nu) = J^+ f_\nu\big(D(z; \nu)\big), \qquad J^+ = (J^\top J)^{-1} J^\top .
$$

$J\dot z$ est la projection orthogonale de la vitesse du modèle complet sur le plan tangent à la variété : c'est la
Galerkin sur variété de [Lee & Carlberg, 2020]. Six arguments, en notant $\langle u, v\rangle_h = h\,u^\top v$,
$\|v\|_E^2 = \langle v, -Av\rangle_h \approx \int k\,v_x^2$ (norme d'énergie) et
$\|r\|_{E^*}^2 = \langle r, (-A)^{-1} r\rangle_h$ (norme duale).

1. **Elle prolonge la Galerkin POD.** Avec $N \equiv 0$, $\dot z = V^\top A V z + V^\top(A\bar u + b)$
   [Benner, Gugercin & Willcox, 2015]. C'est un test (§7).
2. **Elle garde la structure de flot de gradient.** $A$ est symétrique définie négative, donc $f_\nu = -\nabla\Psi_\nu$
   pour le produit $\langle\cdot,\cdot\rangle_h$, avec
   $\Psi_\nu(u) = \tfrac12\langle u, -Au\rangle_h - \langle b, u\rangle_h = \tfrac12\|u - u^*_\nu\|_E^2 + \text{cste}$.
   On en tire $\dot z = -G^{-1}\nabla_z(\Psi_\nu\circ D)$, avec $G = h\,J^\top J$ la métrique induite par
   $\langle\cdot,\cdot\rangle_h$ ($G_{ij} = \langle\partial_{z_i} D, \partial_{z_j} D\rangle_h$), puis
   $\tfrac{d}{dt}\Psi_\nu(D(z)) = -\|J\dot z\|_h^2 \le 0$. L'énergie décroît, les trajectoires latentes restent
   bornées et tendent vers des points critiques. Une dynamique apprise ne le garantit pas.
3. **L'équilibre suit un lemme de Céa sur la variété.** $g(z^*, \nu) = 0$ équivaut à
   $\nabla_z\|D(z; \nu) - u^*_\nu\|_E^2 = 0$ : l'équilibre latent est un point critique de la distance en énergie à
   l'équilibre exact. Si c'est le minimum global, $D(z^*)$ est la meilleure approximation de $u^*_\nu$ sur la variété
   en norme d'énergie, avec la constante 1 du cas symétrique [Céa, 1964]. L'erreur sur $T^*$ est donc tenue par
   l'erreur de reconstruction de $u^*$ en norme d'énergie, d'où cette norme dans la perte (§5).
4. **Elle admet une borne a posteriori.** Avec $e = u - D(z(t))$ et le résidu $r = (I - JJ^+) f_\nu(D(z))$, on a
   $\dot e = Ae + r$. Alors $\tfrac12\tfrac{d}{dt}\|e\|_h^2 = -\|e\|_E^2 + \langle e, r\rangle_h \le
   -\tfrac12\|e\|_E^2 + \tfrac12\|r\|_{E^*}^2$, d'où, pour tout $t$,

   $$
   \|e(t)\|_h^2 + \int_0^t \|e\|_E^2 \;\le\; \|e(0)\|_h^2 + \int_0^t \|r\|_{E^*}^2 .
   $$

   C'est l'estimation d'énergie qui sert de perte au PINN, ici pour un réduit sur variété, dans l'esprit des bornes
   a posteriori des bases réduites paraboliques [Grepl & Patera, 2005]. Elle se calcule pour chaque matériau
   (certificat) et donne la perte (§5).
5. **Elle fournit le champ de vitesse en temps continu** $g(z, \nu_q)$ que demande la Liouville
   ($\partial_t p_q + \nabla_z\cdot(g\,p_q) = 0$). La LSPG de Lee et Carlberg n'est définie qu'après discrétisation en
   temps, et vise le transport.
6. **Limites.**
   - Elle est intrusive ($A$, $b$), comme la Galerkin POD.
   - Chaque évaluation décode et applique $A$, en $O(N)$ : rien n'est gagné sans hyper-réduction si $N$ est grand.
     Sans importance à $N = 50$.
   - Le champ latent est non linéaire : pas d'exponentielle, il faut un solveur d'EDO implicite (BDF) et Newton pour
     les équilibres.
   - $\Psi_\nu\circ D$ n'est pas convexe : plusieurs équilibres sont possibles. On le vérifie (§8).

La Galerkin non linéaire de Marion et Temam projette sur les grosses échelles ($V^\top f$). La projection sur le plan
tangent, elle, garde le flot de gradient.

## 5. Données et perte

**Données.** Trajectoires exactes du modèle semi-discret : $A(\nu)$ est symétrique, donc
$u(t) = u^* + Q\,e^{\Lambda t} Q^\top (u_0 - u^*)$, en float64 et sans erreur en temps. Instants $t_j = (j/100)^2$,
serrés dans la couche initiale, plus l'équilibre : 102 clichés par matériau.
- Apprentissage : les 400 matériaux de main.py qui ont servi à la POD (40 800 clichés).
- Suivi : 64 nouveaux tirages (graine à part), pour choisir les paramètres retenus.
- Test : les 100 matériaux n° 400 à 499 de main.py, jamais vus.
- Liouville : 2^8 nœuds QMC de Sobol brouillés [Owen, 1997], jamais vus.

On entraîne sur le modèle complet plutôt que sur le PINN : la Galerkin exige $A$ et $b$ de toute façon, et le modèle
complet est exact et peu coûteux.

**Perte.** Avec $\hat z = E(u)$ la projection de la vraie solution, et les normes du §4 prises avec le matériau du
cliché :

$$
L(\theta) = E_\nu\Big[\int_0^1 \big(\underbrace{\|u - D_\theta(\hat z)\|_E^2}_{(a)}
+ \underbrace{\|(I - \Pi_\theta) f_\nu(D_\theta(\hat z))\|_{E^*}^2}_{(b)}\big)\,dt
+ \underbrace{\|u^*_\nu - D_\theta(E(u^*_\nu))\|_E^2}_{(c)} + \underbrace{\|u_0 - D_\theta(z_0)\|_h^2}_{(d)}\Big],
\qquad \Pi_\theta = JJ^+ .
$$

- **(a) Projection, en norme d'énergie.** C'est le terme de données. La norme d'énergie, parce que Galerkin est optimale
  dans cette norme (§4.3) et que $f = AD + b$ contient $u_{xx}$ : un ajustement $L^2$ laisse passer des oscillations à
  l'échelle de la maille, que $A$ amplifie d'un facteur $4k/h^2 \approx 10^4$.
- **(b) Résidu.** C'est le $r$ de la borne, évalué sur la vraie solution projetée plutôt que sur la trajectoire
  réduite : pas d'EDO dans la boucle d'entraînement. Il est nul si et seulement si la vitesse complète est tangente à
  la variété sur les données : les variables latentes prédisent alors leur propre évolution, c'est l'« hypothèse
  essentielle » du support (p. 2). Avec $N \equiv 0$, c'est le terme de fermeture de la Galerkin POD. Il prolonge aux
  variétés l'ajout des dérivées en temps aux clichés [Kunisch & Volkwein, 2001] et la cohérence sur $\dot z$ de
  [Champion et al., 2019], mais avec Galerkin au lieu d'une dynamique apprise.
- **(c) Équilibre ($t = \infty$), en norme d'énergie** : pour $T^*$ (§4.3).
- **(d) État initial, en norme $L^2$** : le terme $\|e(0)\|^2$ de la borne. Il force $N(z_0, \nu)$ à ne pas dépendre de
  $\nu$.

Tous les poids valent 1 : chaque terme est dans les unités de la borne, rien n'est réglé à la main (comme pour le
PINN). L'intégrale en temps se fait par les trapèzes en $s$, $dt = 2s\,ds$ ; l'espérance en $\nu$ est la moyenne sur
les 400 matériaux.

**Trois pertes**, pour séparer l'effet de la norme de celui du résidu sur l'erreur de la Galerkin (et pas seulement
sur la reconstruction) :
- `l2` : (a), (c), (d) en norme $L^2$, sans (b). C'est la perte de [Lee & Carlberg, 2020] ;
- `energie` : (a) et (c) en norme d'énergie, (d) en norme $L^2$ (c'est le terme $\lVert e(0)\rVert_h^2$ de la borne),
  sans (b) ;
- `complete` : tous les termes.

## 6. Entraînement

- **Lots sans biais.** Pour chaque matériau tiré, l'état initial, l'équilibre et 62 instants de la trajectoire tirés
  uniformément, pondérés pour que l'espérance de la perte du lot soit la perte (vérifié, §7).
- **Optimisation**, en float64 (A est en $1/h^2$), avec JAX et optax : Adam [Kingma & Ba, 2015], taux de $10^{-3}$ à
  $10^{-5}$ en décroissance exponentielle, 20 000 itérations, lots de 32 matériaux × 64 clichés ; puis L-BFGS
  [Liu & Nocedal, 1989], 2000 itérations sur un lot fixe de 128 matériaux × 64 clichés. C'est le schéma du PINN.
- **Dans la perte**, $J$ par différentiation automatique en mode direct (2 directions), $\Pi f$ par une résolution
  2 × 2, la norme duale par $(-A)^{-1}$ précalculée pour chaque matériau.
- **Paramètres retenus** : ceux de plus petite perte exacte sur les 64 matériaux de suivi, mesurée toutes les 100
  itérations.
- **Où** : sur PlaFRIM (cluster de formation), un nœud de 24 cœurs par cas, les trois pertes en parallèle sur un tiers
  du nœud chacune ([`plafrim/variete.sbatch`](../plafrim/variete.sbatch)).

## 7. Validation : tests élémentaires

[`validation/valid_variete.py`](../validation/valid_variete.py), environ 30 s pour les tests 1 à 4.

Chaque test compare à une valeur connue et s'arrête sur une assertion s'il sort de sa tolérance. Valeurs mesurées
(conductivité / source) :

| Test | Ce qui est vérifié | Écart mesuré |
|---|---|---|
| 1. Trajectoires exactes | diagonalisation de $A(\nu)$ contre `ChaleurJAX` (exponentielle de Padé), relatif | 2e-13 / 1e-13 |
| 2. Réseau nul ($N \equiv 0$) | décodeur = POD ; champ, trajectoires (BDF, rtol 1e-10) et équilibres (Newton) = Galerkin POD à $\nu$ entier, exacte | 0 ; 1e-14 ; 1e-10 ; 2e-14 |
| | les trois pertes = calcul numpy indépendant (expm, trapèzes) | ≤ 3e-13 |
| | estimateur par lots sans biais : moyenne de 4000 lots / perte exacte (contrôle ponctuel sur 200 000 lots : 1,0003 / 0,9991) | 1,2 et 2,2 écarts-types |
| 3. Réseau aléatoire (correction de 1 % de $u - \bar u$) | $E(D(z;\nu)) = z$ ; jacobienne / différences finies | 1e-15 ; 1e-9 |
| | $\lambda_{\min}(J^\top J) \ge 1$ ; $J^\top(f - Jg) = 0$ ; $g$ = moindres carrés numpy | 1,000000 ; 3e-16 ; 2e-14 |
| | $\Psi_\nu(D(z(t)))$ décroissante (401 instants) ; tolérance de l'EDO (1e-10 contre 1e-12) | aucune hausse ; 1e-10 |
| 4. Équilibres | $\lvert g(z^*)\rvert$ (Newton) ; $\max \operatorname{Re}\lambda(\partial_z g)$ ; $z(t = 5)$ contre $z^*$ | 1e-13 ; −7,0 / −9,9 ; 6e-13 |
| | identité $\lVert D(z^*) - u^*\rVert_E = \lVert f(D(z^*))\rVert_{E^*}$ (normes de la perte) | 8e-13 |
| 5. Décodeurs entraînés (100 matériaux de test, 2001 instants) | borne a posteriori vraie pour chaque matériau et à chaque instant | oui, pour les 6 décodeurs |
| | efficacité de la borne à $t = 1$, moyenne / max (pertes l2, énergie, complète) | conductivité 1,4 / 3,4 ; 2,8 / 4,9 ; 1,6 / 2,4 — source 1,2 / 1,7 ; 1,9 / 2,4 ; 1,5 / 1,9 |
| | Céa : $\lVert D(z^*) - u^*\rVert_E \le \lVert D(E(u^*)) - u^*\rVert_E$ | 100 matériaux sur 100, pour les 6 décodeurs |
| 6. | perte de test de chaque décodeur / celle de la POD, pour sa propre perte (l2, énergie, complète) | conductivité 2,9e-3 ; 1,6e-3 ; 2,3e-3 — source 2,0e-4 ; 8,1e-5 ; 1,0e-4 |

Le test 6 est fait sur les matériaux de test, jamais vus : aucun décodeur ne surapprend.

## 8. Résultats

Calculs sur PlaFRIM (tâches 1928294 et 1928295, un nœud de 24 cœurs par cas), le 16 décembre 2026. Figures :
`resultats/variete_{conductivite,source}.png`.

<p align="center"><img src="../resultats/variete_conductivite.png" width="100%"></p>

### 8.1 Entraînement

| Perte | durée (un tiers de nœud) | conductivité : perte complète de suivi / POD | source : perte complète de suivi / POD |
|---|---|---|---|
| `l2` | 4,5 min | 1,2e-2 | 9,7e-4 |
| `energie` | 5,5 min | 3,1e-3 | 1,2e-4 |
| `complete` | 12 min | 1,2e-3 | 7,3e-5 |

- La perte de suivi (64 matériaux à part) décroît jusqu'au bout : les paramètres retenus sont ceux de la dernière
  itération, dans les 6 cas. L'entraînement n'est donc pas convergé ; L-BFGS apporte un dernier facteur 1,6 à 9
  (figure, en haut à gauche).
- Le résidu (b) baisse avec les trois pertes : mieux reconstruire rend la vitesse presque tangente à la variété. Mais
  il finit 2 à 18 fois plus bas quand il est dans la perte. Sur les matériaux de suivi, il passe de 2,2e-3 (POD) à
  3,9e-5 avec `l2`, 1,2e-5 avec `energie` et 2,8e-6 avec `complete` en conductivité ; en source, de 3,8e-4 à 6,3e-7,
  8,6e-8 et 3,6e-8.

### 8.2 Matériaux de test : projection, Galerkin, borne

| Conductivité | projection, trajectoires | Galerkin, trajectoires | Galerkin, équilibres | $\max_t \lvert\Delta T\rvert$ | $\lvert\Delta T^*\rvert$ | borne : efficacité |
|---|---|---|---|---|---|---|
| POD ($d_\nu = 2$) + Galerkin : le réduit actuel | 2,0e-2 / 1,6e-1 | 2,2e-2 / 2,2e-1 | 2,3e-2 / 1,6e-1 | 2,2e-3 / 1,5e-2 | 5,8e-4 / 5,7e-3 | — |
| POD ($\nu$ entier) + Galerkin : variété plate | 2,0e-2 / 1,6e-1 | 2,2e-2 / 2,4e-1 | 2,2e-2 / 1,7e-1 | 2,5e-3 / 1,9e-2 | 7,0e-4 / 7,9e-3 | 1,0 / 1,1 |
| variété, perte `l2` | 3,8e-4 / 2,4e-2 | 4,8e-4 / 2,7e-2 | 3,2e-4 / 6,6e-3 | 3,0e-4 / 4,6e-3 | 3,2e-6 / 2,9e-5 | 1,4 / 3,4 |
| variété, perte `energie` | 2,7e-4 / 2,0e-2 | 2,9e-4 / 2,2e-2 | 2,4e-4 / 7,8e-3 | 1,2e-4 / 1,4e-3 | 3,3e-6 / 3,7e-5 | 2,8 / 4,9 |
| **variété, perte `complete`** | 3,1e-4 / 1,9e-2 | **3,3e-4 / 2,0e-2** | 2,8e-4 / 1,3e-2 | **8,7e-5 / 1,2e-3** | **2,7e-6 / 3,3e-5** | 1,6 / 2,4 |

| Source | projection, trajectoires | Galerkin, trajectoires | Galerkin, équilibres | $\max_t \lvert\Delta T\rvert$ | $\lvert\Delta T^*\rvert$ | borne : efficacité |
|---|---|---|---|---|---|---|
| POD ($d_\nu = 2$) + Galerkin : le réduit actuel | 1,2e-2 / 4,5e-2 | 1,2e-2 / 4,5e-2 | 1,5e-2 / 4,5e-2 | 7,9e-4 / 1,4e-3 | 3,9e-4 / 1,1e-3 | — |
| POD ($\nu$ entier) + Galerkin : variété plate | 1,2e-2 / 4,5e-2 | 1,2e-2 / 4,5e-2 | 1,5e-2 / 4,5e-2 | 7,9e-4 / 1,4e-3 | 4,1e-4 / 1,2e-3 | 1,0 / 1,3 |
| variété, perte `l2` | 1,2e-4 / 6,0e-4 | 1,3e-4 / 6,2e-4 | 1,3e-4 / 6,0e-4 | 1,5e-5 / 5,3e-5 | 2,6e-6 / 1,6e-5 | 1,2 / 1,7 |
| variété, perte `energie` | 3,3e-5 / 2,6e-4 | 3,4e-5 / 2,6e-4 | 3,0e-5 / 1,5e-4 | 1,7e-5 / 6,9e-5 | 4,9e-7 / 2,7e-6 | 1,9 / 2,4 |
| **variété, perte `complete`** | 3,4e-5 / 2,4e-4 | **3,4e-5 / 2,4e-4** | 3,3e-5 / 1,3e-4 | **2,0e-5 / 5,7e-5** | **6,4e-7 / 3,3e-6** | 1,5 / 1,9 |

*Erreur relative $L^2$ par matériau et par instant (51 instants de 0 à 1), moyenne / max sur les 100 matériaux de
test ; $\Delta T$ : écart de $T = h\sum_i u_i$, par matériau, moyenne / max ; efficacité de la borne à $t = 1$,
$\big[(\lVert e(0)\rVert_h^2 + \int_0^1\lVert r\rVert_{E^*}^2)/(\lVert e(1)\rVert_h^2 + \int_0^1\lVert e\rVert_E^2)\big]^{1/2}$,
moyenne / max.*

**Lecture.**
1. **À $d_u = 2$, la variété divise l'erreur de Galerkin par 68 en conductivité et par 330 en source** (moyennes,
   perte complète, contre le réduit actuel). Le maximum baisse d'un facteur 11 et 190, l'erreur sur $T(t)$ d'un
   facteur 25 et 40, celle sur $T^*$ d'un facteur 200 et 600.
2. **Le gain vient du décodeur, pas du matériau entier.** La variété plate ($N \equiv 0$, $\nu$ entier) fait comme le
   réduit actuel, et même un peu moins bien en conductivité : avec 2 modes, la limite est la POD, pas le sous-espace
   actif.
3. **La fermeture tient sur la variété.** L'erreur de Galerkin reste à 8 % (conductivité) et 1 % (source) de l'erreur
   de projection avec la perte complète, 25 % et 3 % avec la perte `l2`. Les variables latentes suffisent à prédire
   leur évolution : l'hypothèse essentielle du support est satisfaite.
4. **La norme d'énergie compte le plus pour les champs**, le résidu pour $T(t)$ et la borne. Passer de `l2` à
   `energie` divise l'erreur moyenne des champs par 1,6 (conductivité) et 3,8 (source). Ajouter le résidu
   (`complete`) divise encore $\max_t \lvert\Delta T\rvert$ par 1,4 en conductivité et resserre la borne (efficacité
   1,6 au lieu de 2,8). En source, `l2` reste le meilleur sur $T(t)$ (1,5e-5) : $T$ est une moyenne de $u$, que la
   norme $L^2$ ajuste directement.
5. **Un matériau reste à part en conductivité** : le n° 429, $k = (2{,}43\,; 0{,}53\,; 1{,}84)$, dans la queue de la
   loi. La variété fait passer son erreur de 22 % à 2,0 %, mais c'est une limite de représentation (projection :
   1,9 %), pas de fermeture. Le suivant est à 0,62 % ; sans les trois pires, le maximum est de 0,26 %.
6. **La borne a posteriori est vraie partout et fine** : efficacité de 1,2 à 2,8 en moyenne, 4,9 au pire. Elle ne
   demande que $z(t)$, $A$ et $b$, pas la solution complète : c'est un certificat par matériau. Pour la POD, elle est
   presque exacte (1,0) : l'erreur est dans les modes rapides, asservis au résidu ($e \approx (-A)^{-1} r$), le cas
   d'égalité de l'inégalité de Young du §4.4.
7. **Céa** : pour chaque matériau de test, l'équilibre de Galerkin est au moins aussi proche de $u^*$, en norme
   d'énergie, que la projection de $u^*$. Rien n'indique d'équilibre parasite (tous attractifs :
   $\max\operatorname{Re}\lambda(\partial_z g) = -5{,}8$ et $-9{,}9$ aux nœuds QMC).

### 8.3 Liouville réduite contre la référence

Caractéristiques aux mêmes $Q = 2^8$ nœuds QMC pour toutes les lignes (méthode de
[`main_liouville_pinn.py`](../main_liouville_pinn.py)), contre le Monte Carlo à $2^{20}$ tirages :

| $Q = 2^8$ | conductivité : $\max_t \lvert\Delta E[T(t)]\rvert$ | $\max_t W_1/\sigma$ | $\lvert\Delta E[T^*]\rvert$ | source : $\max_t \lvert\Delta E[T(t)]\rvert$ | $\max_t W_1/\sigma$ | $\lvert\Delta E[T^*]\rvert$ |
|---|---|---|---|---|---|---|
| IC à 95 % de la référence | 1e-4 | | | 3e-5 | | |
| complet (quadrature seule) | 6,6e-5 | 0,026 | 3,1e-8 | 1,7e-5 | 0,052 | 1,7e-5 |
| POD ($d_\nu = 2$) + Galerkin | 1,2e-3 | 0,041 | 3,4e-4 | 7,4e-4 | 0,086 | 1,6e-5 |
| POD ($\nu$ entier) + Galerkin | 1,8e-3 | 0,041 | 5,1e-4 | 7,4e-4 | 0,086 | 1,4e-5 |
| variété, perte `l2` | 2,2e-4 | 0,026 | 1,4e-7 | 1,7e-5 | 0,052 | 1,7e-5 |
| variété, perte `energie` | 5,8e-5 | 0,026 | 7,6e-8 | 1,8e-5 | 0,052 | 1,8e-5 |
| **variété, perte `complete`** | **5,6e-5** | **0,026** | 9,0e-7 | **2,0e-5** | **0,052** | 1,7e-5 |
| PINN | 1,2e-4 | 0,030 | 1,7e-5 | 6,5e-5 | 0,053 | 2,0e-5 |

Écarts au modèle complet aux mêmes nœuds (appariés : sans l'erreur de quadrature commune) :

| Écarts appariés | conductivité : $\max_t \lvert\Delta E[T(t)]\rvert$ | $\max_t W_1/\sigma$ | $\lvert\Delta E[T^*]\rvert$ | source : $\max_t \lvert\Delta E[T(t)]\rvert$ | $\max_t W_1/\sigma$ | $\lvert\Delta E[T^*]\rvert$ |
|---|---|---|---|---|---|---|
| POD ($d_\nu = 2$) + Galerkin | 1,3e-3 | 3,8e-2 | 3,4e-4 | 7,4e-4 | 8,2e-2 | 1,6e-6 |
| variété, perte `l2` | 2,6e-4 | 1,2e-2 | 1,7e-7 | 3,3e-6 | 4,4e-3 | 2,2e-7 |
| variété, perte `energie` | 1,5e-5 | 3,3e-3 | 4,5e-8 | 1,5e-5 | 2,1e-3 | 1,2e-7 |
| **variété, perte `complete`** | **2,5e-5** | **2,1e-3** | 9,3e-7 | **2,0e-5** | **9,0e-4** | 6,6e-8 |
| PINN | 1,5e-4 | 1,4e-2 | 1,7e-5 | 6,1e-5 | 2,7e-2 | 2,6e-6 |

**Lecture.**
1. **La variété atteint le plancher de quadrature dans les deux cas.** Contre la référence, ses erreurs sont celles
   du modèle complet aux mêmes nœuds (5,6e-5 contre 6,6e-5 en conductivité, 2,0e-5 contre 1,7e-5 en source, et les
   mêmes $W_1/\sigma$) : à $Q = 2^8$, l'erreur du réduit ne se voit plus.
2. **Les écarts appariés la mesurent quand même.** Sur $E[T(t)]$, la variété est 50 fois plus proche du complet que
   la POD en conductivité, 37 fois en source ; sur la loi de $T(t)$ ($W_1/\sigma$), 18 et 90 fois.
3. **Elle fait mieux que le PINN**, jusqu'ici le meilleur réduit : 6 fois plus près du complet sur $E[T(t)]$ en
   conductivité, 3 fois en source, et 7 à 30 fois sur $W_1/\sigma$. Le PINN n'a pas de plan latent ; la variété garde
   le plan de la POD, la Galerkin et sa borne.
4. **Coût** : 4 à 7 s pour les 256 matériaux (EDO latente de tous les matériaux en une seule, BDF), contre moins
   d'une seconde pour la POD (exponentielle exacte) et 1 s pour le PINN.

## 9. Bilan et suite

**Bilan.**
- **Le bon encodeur-décodeur non linéaire n'est pas une U-Net, mais une correction de la POD conditionnée par le
  matériau.** À $d_u = 2$, un autoencodeur, même non linéaire, ne bat pas la POD : il manque une dimension, pas de la
  courbure. Donner $\nu$ au décodeur, connu pour chaque nuage de la Liouville, la fournit.
- **La Galerkin dans l'espace latent est cohérente** : elle prolonge la Galerkin POD, garde le flot de gradient
  (énergie décroissante, équilibres stables) et admet une borne a posteriori, vraie et fine (efficacité ≤ 5).
- **Les erreurs baissent de deux ordres de grandeur** à $d_u = 2$ (68 et 330 fois en moyenne), la fermeture reste
  vérifiée, et la Liouville atteint le plancher de quadrature dans les deux cas, en battant le PINN.
- **Perte** : la norme d'énergie est l'essentiel ; le résidu améliore $T(t)$, la loi de $T(t)$ et la borne. La perte
  complète est retenue par défaut.

**Limites.**
- Intrusive ($A$, $b$), comme la Galerkin POD : il faut le modèle complet, pour les données et pour le champ latent.
- L'entraînement n'est pas convergé (dernière itération retenue dans les 6 cas).
- Le matériau n° 429 en conductivité (2 %), dans la queue de la loi : une limite de représentation.
- Pas de volumes finis : le décodeur dépend de $\nu$, il faudrait décoder chaque nuage avec son matériau, alors que
  `Statistiques.depuis_volumes_finis` agrège les masses avant de décoder. Avec un état initial fixé, les
  caractéristiques sont de toute façon exactes et bien moins chères.

**Suite.**
1. Volumes finis par matériau : décoder chaque nuage $p_q$ avec $\nu_q$, pour comparer au transport en grille.
   Fait : [liouville_variete.md](liouville_variete.md), avec le nombre de modes au seuil du bruit, les maillages
   $N + 1 = 75$ et 102 et les coûts.
2. Entraîner plus longtemps, et avec plus de matériaux dans les queues (option `--n-app`), pour le matériau n° 429.
3. Version non intrusive : le même décodeur entraîné sur le PINN, avec une dynamique latente apprise comme
   `InferenceOperateurs`.

## 10. Reproduire

```bash
python3 validation/valid_variete.py                      # tests 1 à 4 ; 5 et 6 si les décodeurs sont entraînés
python3 main_variete.py --cas conductivite --rapide      # essai de bout en bout (≈ 30 s, dossier temporaire)
sbatch plafrim/variete.sbatch conductivite                # PlaFRIM : 3 pertes en parallèle, puis évaluation
python3 main_variete.py --cas conductivite               # en local : entraîne (≈ 15 min par perte) ou charge, puis évalue
python3 main_variete.py --cas conductivite --figure      # figure seule, depuis le .npz
```

| Fichier | Rôle |
|---|---|
| [`reduction/variete.py`](../reduction/variete.py) | trajectoires exactes, `VarieteConditionnee`, `Donnees`, `Lots`, perte, `entrainer`, `GalerkinVariete` |
| [`main_variete.py`](../main_variete.py) | entraînement ou chargement, erreurs de test, borne, Liouville, figure |
| [`validation/valid_variete.py`](../validation/valid_variete.py) | tests élémentaires |
| [`plafrim/variete.sbatch`](../plafrim/variete.sbatch) | tâche Slurm d'un cas |

## Références

- A. Iollo, *Réduction d'incertitude par l'équation de Liouville*, support de cours.
- K. Lee, K. Carlberg, Model reduction of dynamical systems on nonlinear manifolds using deep convolutional
  autoencoders, *J. Comput. Phys.* 404:108973, 2020. <https://arxiv.org/abs/1812.08373>
- J. Barnett, C. Farhat, Y. Maday, Neural-network-augmented projection-based model order reduction for mitigating the
  Kolmogorov barrier to reducibility, *J. Comput. Phys.* 492:112420, 2023. <https://arxiv.org/abs/2212.08939>
- S. Fresca, A. Manzoni, POD-DL-ROM: enhancing deep learning-based reduced order models for nonlinear parametrized
  PDEs by proper orthogonal decomposition, *Comput. Methods Appl. Mech. Engrg.* 388:114181, 2022.
  <https://arxiv.org/abs/2101.11845>
- M. Marion, R. Temam, Nonlinear Galerkin methods, *SIAM J. Numer. Anal.* 26(5):1139–1157, 1989.
  <https://doi.org/10.1137/0726063>
- D. Amsallem, C. Farhat, Interpolation method for adapting reduced-order models and application to aeroelasticity,
  *AIAA J.* 46(7):1803–1813, 2008. <https://doi.org/10.2514/1.35374>
- O. Ronneberger, P. Fischer, T. Brox, U-Net: Convolutional networks for biomedical image segmentation, *MICCAI*, 2015.
  <https://arxiv.org/abs/1505.04597>
- F. Falck et al., A multi-resolution framework for U-Nets with applications to hierarchical VAEs, *NeurIPS*, 2022.
  <https://arxiv.org/abs/2301.08187>
- P. Benner, S. Gugercin, K. Willcox, A survey of projection-based model reduction methods for parametric dynamical
  systems, *SIAM Review* 57(4):483–531, 2015. <https://doi.org/10.1137/130932715>
- J. Céa, Approximation variationnelle des problèmes aux limites, *Ann. Inst. Fourier* 14(2):345–444, 1964.
  <https://doi.org/10.5802/aif.181>
- M. A. Grepl, A. T. Patera, A posteriori error bounds for reduced-basis approximations of parametrized parabolic
  partial differential equations, *ESAIM: M2AN* 39(1):157–181, 2005. <https://doi.org/10.1051/m2an:2005006>
- K. Kunisch, S. Volkwein, Galerkin proper orthogonal decomposition methods for parabolic problems, *Numer. Math.*
  90(1):117–148, 2001. <https://doi.org/10.1007/s002110100282>
- K. Champion, B. Lusch, J. N. Kutz, S. L. Brunton, Data-driven discovery of coordinates and governing equations,
  *PNAS* 116(45):22445–22451, 2019. <https://doi.org/10.1073/pnas.1906995116>
- A. B. Owen, Scrambled net variance for integrals of smooth functions, *Ann. Statist.* 25:1541–1562, 1997.
- X. Glorot, Y. Bengio, Understanding the difficulty of training deep feedforward neural networks, *AISTATS*, 2010.
- D. P. Kingma, J. Ba, Adam: a method for stochastic optimization, *ICLR*, 2015. <https://arxiv.org/abs/1412.6980>
- D. C. Liu, J. Nocedal, On the limited memory BFGS method for large scale optimization, *Math. Program.* 45:503–528,
  1989. <https://doi.org/10.1007/BF01589116>
