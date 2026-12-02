# Contribution Saad — Données et shifts (Expérience E2)

Dans le protocole de l'[issue #19](https://github.com/samichaquir/Projet_HDDL_flat_minima/issues/19),
ce dossier fournit le chargement commun des données, les transformations de
l'expérience E2 (covariate shift), leur calibration sur la validation et la
figure de contrôle visuel.

## Interface

### Chargement commun

```python
from donnees.chargement import load_splits

splits = load_splits()
x_train, y_train = splits["train"]  # (1077, 64), (1077,)
x_val, y_val = splits["val"]        # (360, 64),  (360,)
x_test, y_test = splits["test"]     # (360, 64),  (360,)
```

`load_splits()` charge `sklearn.datasets.load_digits()`, normalise les pixels
en `float32` dans $[0, 1]$ (division par $16{,}0$) et reproduit exactement la
séparation stratifiée 60 / 20 / 20 (`random_state=42`) de `experiment.load_data()`.
Les étiquettes `y` sont de type `torch.long`.

### Application d'un shift

```python
from donnees.shifts import apply_shift

x_shifted = apply_shift(x_test, kind="bruit", severity=2, seed=0)
```

- `kind` $\in \{\text{"bruit"}, \text{"translation"}, \text{"contraste"}\}$.
- `severity` $\in \{0, 1, 2, 3\}$ (`severity=0` renvoie une copie inchangée de `x`).
- `seed` est obligatoire (pas de valeur par défaut) pour garantir que tous les
  modèles évalués en E2 voient exactement les mêmes images décalées.
- Les paramètres numériques ne sont pas codés en dur : ils sont lus dans
  `configs/shifts.json` (chemin résolu relativement à `donnees/shifts.py`,
  surchargeable via `config_path`).
- Le tenseur `x` n'est jamais modifié sur place et un générateur local
  `torch.Generator(device="cpu")` laisse les RNG globaux de PyTorch et NumPy intacts.

## Définitions : covariate shift et label shift

### Covariate shift (étudié expérimentalement dans E2)

La distribution des entrées change ($p'(x) \neq p(x)$) tandis que la relation
conditionnelle entrée $\to$ étiquette reste théoriquement inchangée
($p'(y \mid x) = p(y \mid x)$). Les trois transformations opèrent sur les images
reformatées en $8 \times 8$ :

- **Bruit gaussien (`bruit`)** : $x' = \mathrm{clip}(x + \sigma \cdot z,\, 0,\, 1)$, avec $z \sim \mathcal{N}(0, I)$.
- **Translation sous-pixel (`translation`)** : pour $d \in [0, 1]$, $x' = (1 - d)\,x + d\,T_1(x)$, où $T_1(x)$ est le décalage d'1 pixel (remplissage par des zéros) dans une direction tirée au hasard par image parmi haut, bas, gauche, droite. Comme il s'agit d'une combinaison convexe, $x'$ reste dans $[0, 1]$.
- **Contraste (`contraste`)** : rapprochement vers la moyenne $m$ de chaque image, $x' = \mathrm{clip}(m + c \cdot (x - m),\, 0,\, 1)$ avec $c \in (0, 1)$.

**Utilisation en E2 :** tous les modèles sont évalués sur le jeu de **test** avec les mêmes graines de shift (proposition : graines `0` à `4`, accuracy moyennée sur les 5 graines), afin que les comparaisons entre modèles soient appariées.

### Label shift (traité analytiquement)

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

## Sévérités calibrées sur la validation

La calibration est réalisée **uniquement sur la validation** (le jeu de test
n'est jamais accédé), à partir du modèle de référence fixé par l'issue #19 :
MLP 64-64-10 (ReLU), SGD sans momentum, $\eta = 0{,}1$, $B = 64$, graine $0$,
arrêt dès $L_{\text{train}} \le 0{,}01$ (atteint en 413 époques,
$L_{\text{train}} = 0{,}0100$, $\mathrm{acc}_{\text{val}} = 96{,}94\,\%$).

Les baisses sont moyennées sur 10 graines de shift (`0..9`) et visent des
cibles de 5, 15 et 30 points sous contrainte de monotonie stricte des paramètres :

| Shift | Paramètre | S1 (cible 5 pts) | S2 (cible 15 pts) | S3 (cible 30 pts) |
|---|---|---|---|---|
| **Bruit** | $\sigma$ | `0.19` ($-4{,}97 \pm 1{,}26$ pts, écart $-0{,}03$) | `0.30` ($-14{,}83 \pm 1{,}21$ pts, écart $-0{,}17$) | `0.44` ($-30{,}47 \pm 2{,}67$ pts, écart $+0{,}47$) |
| **Translation** | $d$ (px) | `0.34` ($-5{,}31 \pm 0{,}69$ pts, écart $+0{,}31$) | `0.54` ($-15{,}47 \pm 1{,}61$ pts, écart $+0{,}47$) | `0.70` ($-30{,}19 \pm 2{,}16$ pts, écart $+0{,}19$) |
| **Contraste** | $c$ | `0.42` ($-5{,}00 \pm 0{,}00$ pts, écart $+0{,}00$) | `0.32` ($-15{,}28 \pm 0{,}00$ pts, écart $+0{,}28$) | `0.26` ($-32{,}22 \pm 0{,}00$ pts, écart $+2{,}22$) |

Les résultats détaillés se trouvent dans `configs/shifts.json` et
`resultats/calibration_shifts.csv`. L'aperçu visuel sur deux chiffres de la
validation (`3` et `8`) est enregistré dans `figures/shifts_grille.pdf` et
`figures/shifts_grille.png`.

## Commandes de reproduction

Depuis la racine du dépôt :

```bash
# 1. Calibration sur la validation -> configs/shifts.json et resultats/calibration_shifts.csv
~/miniconda3/envs/modia/bin/python -m donnees.calibration

# 2. Génération de la figure en grille -> figures/shifts_grille.pdf et .png
~/miniconda3/envs/modia/bin/python -m donnees.figure_shifts

# 3. Tests unitaires (7 tests, config temporaire indépendante de la calibration)
~/miniconda3/envs/modia/bin/python -m unittest discover -s donnees -t . -v
```

## Limites

1. **Translation sous-pixel par interpolation linéaire** : la combinaison
   $(1 - d)\,x + d\,T_1(x)$ introduit un léger flou directionnel entre pixels
   voisins. Ce compromis est justifié par la résolution $8 \times 8$ de `digits` :
   une translation entière d'1 px (12,5 % de la largeur) fait déjà chuter
   l'accuracy de 55 pts, et 2 ou 3 px saturent au niveau du hasard ($\approx 9\,\%$),
   ce qui empêcherait de discriminer les modèles et rendrait $\tau$ inutilisable.
2. **Cibles approximatives** : sur 360 images de validation, l'accuracy évolue
   par pas discrets de $1/360 \approx 0{,}28$ point ; pour le contraste
   (déterministe), l'écart atteint $+2{,}22$ pts en S3.
3. **Un seul modèle de référence** : les sévérités sont calibrées sur un seul
   point central de la grille ($\eta = 0{,}1$, $B = 64$, graine 0), puis
   appliquées de manière identique à tous les modèles en E2.
4. **Entraînement provisoire dans `calibration.py`** : la boucle locale
   `train_reference_model` sera remplacée par `train_until` une fois
   `modeles/entrainement.py` fusionné sur `main`.
