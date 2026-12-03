# Donnees MNIST et shifts E2

## Chargement commun

```python
from donnees.chargement import load_splits
splits = load_splits()  # telechargement initial, puis cache data/
x_train, y_train = splits["train"]  # (50000, 784), (50000,)
x_val, y_val = splits["val"]        # (10000, 784), (10000,)
x_test, y_test = splits["test"]     # (10000, 784), (10000,)
```

MNIST est charge avec `torchvision.datasets.MNIST`. Les pixels 28 x 28
sont aplatis en float32 dans [0, 1] (division par 255) ; les labels sont int64.
Le train officiel est partage de facon stratifiee (graine 42), le test officiel
reste intact. `experiment.load_data()` appelle ce meme chargeur.
`root`, `download=False`, `validation_size` et `split_seed` sont configurables.
Le protocole commun conserve les valeurs par defaut pour comparer les modeles.
Documentation : [MNIST dans torchvision](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html).

## Transformations

```python
from donnees.shifts import apply_shift
x_shifted = apply_shift(x_test, kind="bruit", severity=2, seed=0)
```

- Entrees CPU (N, 784), sorties de meme forme, dans [0, 1].
- Bruit : bruit gaussien d'ecart-type sigma, puis clipping.
- Translation : deplacement de d pixels, direction tiree par image parmi
  haut/bas/gauche/droite. Interpolation entre les deux deplacements entiers
  voisins et remplissage par zero, sans bouclage. d peut depasser un pixel.
- Contraste : `m + c * (x - m)`, m etant la moyenne de chaque image.
- Severite 0 : copie identique ; severites 1/2/3 : valeurs calibrees.
- Entrees et generateurs aleatoires globaux preserves.

Tous les modeles E2 utilisent les memes graines de shift (0 a 4), puis on
moyenne leurs accuracies. Les transformations ne changent pas les labels.
Cela suppose que le chiffre reste reconnaissable aux severites retenues.

## Calibration sur MNIST

```bash
python -m donnees.calibration
python -m donnees.figure_shifts
python -m unittest donnees.test_donnees -v
```

Reference : MLP 784-ReLU-64-10, SGD lr=0.1, batch=64, graine 0,
arret a loss train <= 0.01 (plafond 3000 epoques). La calibration refuse de
publier ses resultats si ce seuil n'est pas atteint. Les cibles sont des baisses
de 5, 15 et 30 points d'accuracy sur la validation uniquement, avec 10 graines.
Les ecarts aux cibles sont conserves : ce sont des approximations.
La grille de translation couvre 0.1 a 6 pixels pour la resolution MNIST.

Sorties : `configs/shifts.json` (dataset et statut verifies avant utilisation),
`resultats/calibration_shifts.csv`, `figures/shifts_grille.png` et `.pdf`.
Ces valeurs dependent du modele de reference ; elles sont appliquees telles
quelles aux autres modeles, sans recalibration sur le test.

## Archives Digits

La calibration precedente reste dans `configs/shifts_digits.json`,
`resultats/digits/calibration_shifts.csv` et `figures/digits/shifts_grille.*`.
Elle n'est pas compatible avec MNIST et `apply_shift` la refuse.

## Label shift (traité analytiquement)

Dans un *label shift*, la distribution conditionnelle des images sachant la
classe reste inchangée ($p'(x \mid y) = p(x \mid y)$), mais les proportions des
classes passent de $\pi = (\pi_0, \dots, \pi_{K-1})$ à $\pi' = (\pi'_0, \dots, \pi'_{K-1})$.

Soit $f$ un classifieur fixé et $\mathrm{acc}_k = \mathbb{P}(f(X) = k \mid Y = k)$
son accuracy sur la classe $k$. Comme $p'(x \mid y = k) = p(x \mid y = k)$,
chaque $\mathrm{acc}_k$ est identique sous la nouvelle distribution. Par la
formule des probabilités totales :

$$\mathrm{acc}' = \mathbb{P}'(f(X) = Y) = \sum_{k=0}^{K-1} \mathbb{P}'(Y = k)\,\mathbb{P}'(f(X) = k \mid Y = k) = \sum_{k=0}^{K-1} \pi'_k\,\mathrm{acc}_k.$$

De plus, l'accuracy équilibrée (*balanced accuracy*) est strictement invariante :

$$\mathrm{bacc}' = \frac{1}{K}\sum_{k=0}^{K-1} \mathrm{acc}_k = \mathrm{bacc}.$$

**Conséquence pour le protocole :** rééchantillonner le jeu de test selon de
nouvelles proportions $\pi'$ ne produit aucune information nouvelle par rapport
au vecteur des accuracies par classe $(\mathrm{acc}_k)_k$ déjà calculable sur
le test propre. Le label shift ne nécessite donc pas d'expérience séparée.

## E2 : résultats (MNIST)

### Commandes de reproduction

Les 60 MLP convergés de `resultats/mnist/campagne_sami/` sont évalués sans
réentraînement avec le fichier `configs/shifts.json` figé :

```bash
python -m donnees.evaluation_e2 --output resultats/mnist/e2
python -m donnees.analyse_e2
python -m donnees.figures_e2
python -m unittest discover -s donnees -t . -v
```

Sorties versionnées : `resultats/mnist/e2/e2_runs.csv` (540 lignes, en proportions),
`e2_draws.csv` (2 700 lignes), `config.json` (`models: 60`, `complete_campaign: true`),
`e2_statistics.json`, et les figures reproductibles `figures/e2_tau.{png,pdf}` et
`figures/e2_scatter.{png,pdf}`. La conversion en points de pourcentage ($\times 100$)
est appliquée uniquement à l'affichage et sur les figures, jamais dans les CSV ni dans
le JSON.

**Limite de reproductibilité de la calibration :** relancer `python -m donnees.calibration`
sur une autre machine ou avec une autre version de `torch` peut décaler une sévérité d'un
pas de grille en raison de légères différences numériques à l'entraînement du modèle de
référence. E2 utilise donc le `configs/shifts.json` figé (empreinte SHA-256 enregistrée
dans `resultats/mnist/e2/config.json`).

### Critère principal et tableaux des $\tau$

**Critère principal pré-spécifié (déclaré avant analyse) :** $\tau(\text{sharpness},
\text{baisse moyenne sur les 9 conditions})$, évalué en **global** et **stratifié à
$(\eta, B)$ fixés**, avec la même méthode statistique qu'E1 (`mesures/analyse_e1.py`
et `mesures/controle_hyperparametres.py` : Kendall $\tau_b$, bootstrap par graine
d'entraînement, 2 000 tirages). Les 9 conditions séparées, les $\tau$ conditionnels
et les baselines sont **secondaires et descriptifs** : avec un grand nombre de $\tau$,
quelques intervalles de confiance excluant 0 peuvent résulter du hasard (comparaisons
multiples).

#### Critère principal (baisse moyenne sur les 9 conditions, 60 modèles)

| Mesure | Global $\tau$ [IC 95 %] | Stratifié $(\eta, B)$ $\tau_{\text{strat}}$ [IC 95 %] | Taille d'effet (pts) |
|---|---|---|---|
| **Baisse moyenne** (`accuracy_drop`) | **+0,542** [+0,478 ; +0,789] | **−0,367** [−0,667 ; −0,042] | min 12,00 / méd 17,77 / max 26,25 ; tiers plat 14,56 vs pointu 22,53 (**+7,97 pts**) |
| **Contrôle accuracy shiftée** (`shifted_accuracy`) | **−0,550** [−0,792 ; −0,481] | **+0,350** [+0,000 ; +0,667] | Accuracy propre E1 : 97,31 % à 97,79 % (écart 0,48 pt) |

#### Détail des 9 conditions (secondaire, descriptif)

| Condition | $\tau(S_r, \text{baisse})$ [IC 95 %] | $\tau_{\text{strat}}(S_r, \text{baisse})$ [IC 95 %] | $\tau(S_r, \text{acc. shiftée})$ [IC 95 %] | Baisse min / méd / max (pts) | Écart tiers pointu − plat |
|---|---|---|---|---|---|
| Bruit S1 | +0,636 [+0,584 ; +0,873] | −0,267 [−0,667 ; +0,214] | −0,643 [−0,880 ; −0,574] | 2,02 / 6,26 / 11,39 | +5,70 pts |
| Bruit S2 | +0,586 [+0,549 ; +0,802] | −0,333 [−0,667 ; +0,083] | −0,592 [−0,810 ; −0,553] | 7,41 / 16,80 / 25,01 | +9,25 pts |
| Bruit S3 | +0,498 [+0,422 ; +0,739] | −0,300 [−0,667 ; +0,250] | −0,507 [−0,746 ; −0,433] | 18,96 / 29,45 / 39,50 | +9,00 pts |
| Translation S1 | +0,437 [+0,293 ; +0,588] | +0,383 [+0,042 ; +0,708] | −0,531 [−0,672 ; −0,445] | 4,18 / 4,72 / 5,08 | +0,28 pt |
| Translation S2 | +0,539 [+0,374 ; +0,691] | +0,233 [−0,253 ; +0,667] | −0,592 [−0,760 ; −0,480] | 12,12 / 14,44 / 15,56 | +1,00 pt |
| Translation S3 | +0,591 [+0,508 ; +0,763] | +0,017 [−0,425 ; +0,548] | −0,627 [−0,777 ; −0,564] | 24,38 / 28,16 / 29,97 | +1,95 pt |
| Contraste S1 | +0,575 [+0,503 ; +0,855] | −0,367 [−0,667 ; +0,000] | −0,582 [−0,864 ; −0,509] | 2,78 / 8,09 / 17,73 | +8,81 pts |
| Contraste S2 | +0,519 [+0,444 ; +0,771] | −0,333 [−0,667 ; +0,167] | −0,524 [−0,771 ; −0,451] | 8,52 / 20,19 / 40,26 | +16,98 pts |
| Contraste S3 | +0,447 [+0,319 ; +0,752] | −0,317 [−0,667 ; +0,333] | −0,449 [−0,749 ; −0,322] | 17,98 / 35,40 / 54,62 | +18,70 pts |

#### $\tau$ conditionnels et baselines (baisse moyenne, secondaire)

- **À $\eta$ fixé** ($n = 15$ par groupe) : $\eta = 0{,}02$ : $+0{,}200$ $[+0{,}176 ; +0{,}613]$ ;
  $\eta = 0{,}05$ : $+0{,}410$ $[+0{,}333 ; +0{,}742]$ ; $\eta = 0{,}1$ : $+0{,}600$ $[+0{,}556 ; +0{,}838]$ ;
  $\eta = 0{,}2$ : $+0{,}295$ $[-0{,}131 ; +0{,}771]$.
- **À $B$ fixé** ($n = 20$ par groupe) : $B = 16$ : $+0{,}537$ $[+0{,}391 ; +0{,}787]$ ;
  $B = 64$ : $+0{,}432$ $[+0{,}352 ; +0{,}764]$ ; $B = 256$ : $+0{,}137$ $[+0{,}075 ; +0{,}655]$.

| Prédicteur (global, $n = 60$) | $\tau(\text{prédicteur}, \text{baisse moy.})$ [IC 95 %] | $\tau(\text{prédicteur}, \text{acc. shiftée moy.})$ [IC 95 %] |
|---|---|---|
| `sharpness` ($S_r$) | +0,542 [+0,478 ; +0,789] | −0,550 [−0,792 ; −0,481] |
| `weight_norm` ($\|w\|_2$) | **−0,603** [−0,750 ; −0,423] | **+0,607** [+0,427 ; +0,750] |
| `lr_over_batch` ($\eta / B$) | **−0,632** [−0,854 ; −0,555] | **+0,639** [+0,562 ; +0,856] |
| `updates` | +0,184 [+0,165 ; +0,273] | −0,185 [−0,266 ; −0,165] |

### Interprétation prudente et limites

- **Paradoxe de Simpson et lien avec H2 :** en global, H2 semble validée ($\tau = +0{,}542$,
  écart de $+7{,}97$ pts entre le tiers le plus pointu et le tiers le plus plat, et jusqu'à
  $+18{,}70$ pts sur Contraste S3). Toutefois, ce lien suit surtout le régime d'optimisation :
  $\eta / B$ ($\tau = -0{,}632$) et $\|w\|_2$ ($\tau = -0{,}603$) prédisent mieux la baisse
  moyenne que la sharpness. À $\eta$ seul fixé ou à $B$ seul fixé, $\tau$ reste positif
  (jusqu'à $+0{,}600$), ce qui est cohérent puisque $\eta / B$ varie encore dans ces groupes.
  Seul le $\tau$ stratifié à $(\eta, B)$ **simultanément** fixés s'inverse
  ($\tau_{\text{strat}} = -0{,}367$, IC $[-0{,}667\,;\, -0{,}042]$) : la borne de l'IC est
  proche de 0, chaque cellule ne compte que 5 graines, et le signe est positif pour la
  translation. Les résultats **ne soutiennent donc pas H2 au-delà de $(\eta, B)$** : à
  hyperparamètres fixés, le lien est faible et plutôt de signe opposé.
- **Contrôle `shifted_accuracy` :** en valeur absolue, $|\tau(S_r, \text{acc. shiftée})|$ est
  légèrement plus fort que $|\tau(S_r, \text{baisse})|$ ($0{,}550$ contre $0{,}542$), surtout
  sur Translation S1 ($0{,}531$ contre $0{,}437$), où l'amplitude de baisse ($0{,}90$ pt) est
  comparable à celle de l'accuracy propre en E1 ($0{,}48$ pt).
- **Positionnement littérature :** l'association globale va dans le sens intuitif de SWAD
  (Cha et al. 2021), mais l'échec du contrôle stratifié et la supériorité des baselines
  $\eta/B$ et $\|w\|_2$ soutiennent plutôt la conclusion d'Andriushchenko et al. (2023) :
  sur cette grille, la platitude ne prédit pas la robustesse sous shift **au-delà** de ce
  qu'expliquent déjà $\eta$ et $B$.
- **Ce que ces résultats ne permettent pas de conclure :** ils portent sur un seul jeu de
  données (MNIST) et une seule architecture (MLP 784-64-10), avec un bootstrap exploratoire
  sur 5 graines d'entraînement seulement (test fixe). Les shifts sont synthétiques et calibrés
  sur un modèle de référence unique ; enfin, $\eta/B$ étant fortement corrélé à la sharpness,
  ces mesures restent purement corrélationnelles et n'établissent aucune relation causale.
- **Intervalles de confiance exploratoires :** le bootstrap par graines tire certaines graines
  plusieurs fois, ce qui duplique des modèles identiques et gonfle $|\tau|$. Les IC sont donc
  asymétriques (l'estimation est souvent proche de la borne intérieure) et doivent être lus
  comme exploratoires ; la méthode est la même qu'en E1, ce qui garde les deux expériences
  comparables.
