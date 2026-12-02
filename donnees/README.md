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
